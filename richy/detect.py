"""Stage 3: find highlight moments.

Inputs:
    data/raw/<id>.mp4                 audio loudness
    data/transcripts/<id>.json        transcript for LLM scoring
    data/raw/<id>.chat.json           optional chat log: [{"timestamp": <seconds from video start>, "message": "..."}]
Outputs:
    data/transcripts/<id>_moments.json   ranked clips: start/end/peak/score/reason
    data/transcripts/<id>.detect/        caches: energy.json, llm_cache.json, rerank_cache.json, signals.json

How it works. Every signal becomes a per-second curve in [0, 1]:
  * energy  loudness (dB) per second, z-scored against a rolling baseline, so a spike means
            "much louder than what's around it", not just "loud video".
  * llm     30 s transcript windows (sliding, overlapping) scored 0-10 by a Groq LLM for how funny,
            shocking or hype they are. The model also names the peak second. Each window adds a
            bump at that peak on top of a lower plateau over the whole window.
  * chat    messages per second (reactions like KEKW/LMAO/"clip it" weighted extra), shifted back
            by chat_delay_seconds because chat reacts late, smoothed and z-scored like energy
            (only if a chat replay exists; ingest downloads it, see chat.py).
The combined curve is a weighted average of the available signals (weights renormalized when a
signal is missing). Peaks are picked greedily from the top; any candidate whose clip window would
overlap an already-picked clip is merged into it (suppressed). Each peak becomes a clip of
[peak - pre_seconds, peak + post_seconds].

Rerank: the top candidates (top_n x candidates_factor) then go through a second LLM pass that
sees them side by side with a minute of transcript, the chat digest and loudness spikes, scores
each as a standalone short and picks clean start/end points. Finally, edges snap to pauses.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
import math
import os
import subprocess
import tempfile
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from .config import DetectConfig, LLMConfig, Settings
from .utils import RichyError, get_env, make_progress, media_duration, read_json, require_binary, write_json_atomic

log = logging.getLogger("richy.detect")

PROMPT_VERSION = 1
ENERGY_RATE = 8000  # Hz; plenty for loudness, keeps the pipe small
SILENCE_DB = -60.0  # floor so digital silence doesn't drag the baseline to -inf
LLM_PEAK_SIGMA = 4.0  # seconds; width of the bump around the LLM's chosen peak
LLM_PLATEAU = 0.6  # fraction of a window's score applied to the whole window


class DetectError(RichyError):
    pass


@dataclass
class DetectResult:
    video_id: str
    moments_path: Path
    moments: list[dict[str, Any]]
    skipped: bool = False


@dataclass(frozen=True)
class _Paths:
    video: Path
    meta: Path
    chat: Path
    transcript: Path
    out: Path
    cache: Path


def moments_path(cfg: Settings, video_id: str) -> Path:
    return cfg.paths.transcripts_dir / f"{video_id}_moments.json"


def _paths(cfg: Settings, video_id: str) -> _Paths:
    raw, tr = cfg.paths.raw_dir, cfg.paths.transcripts_dir
    return _Paths(
        video=raw / f"{video_id}.mp4",
        meta=raw / f"{video_id}.json",
        chat=raw / f"{video_id}.chat.json",
        transcript=tr / f"{video_id}.json",
        out=moments_path(cfg, video_id),
        cache=tr / f"{video_id}.detect",
    )


# --------------------------------------------------------------------------- helpers

def _rolling_z(x: np.ndarray, window: float, min_std: float) -> tuple[np.ndarray, np.ndarray]:
    """z-score of each sample against a centered rolling mean/std. Returns (z, mean)."""
    n = len(x)
    if n == 0:
        return x.copy(), x.copy()
    half = max(1, int(window) // 2)
    c1 = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    c2 = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    idx = np.arange(n)
    lo, hi = np.clip(idx - half, 0, n), np.clip(idx + half + 1, 0, n)
    cnt = hi - lo
    mean = (c1[hi] - c1[lo]) / cnt
    std = np.sqrt(np.maximum((c2[hi] - c2[lo]) / cnt - mean**2, 0.0))
    return (x - mean) / np.maximum(std, min_std), mean


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or len(x) == 0:
        return x.astype(np.float64)
    return np.convolve(x, np.ones(width) / width, mode="same")


def _moving_max(x: np.ndarray, radius: int) -> np.ndarray:
    out = x.copy()
    for k in range(1, radius + 1):
        out[k:] = np.maximum(out[k:], x[:-k])
        out[:-k] = np.maximum(out[:-k], x[k:])
    return out


# --------------------------------------------------------------------------- signal 1: audio energy

def _loudness_db(video: Path, duration: float | None, quiet: bool = False) -> np.ndarray:
    """RMS loudness (dBFS) for each second of the video's audio, streamed from ffmpeg."""
    exe = require_binary("ffmpeg")
    cmd = [exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(video),
           "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(ENERGY_RATE), "-f", "s16le", "-"]
    per_second = ENERGY_RATE * 2  # bytes
    rms: list[np.ndarray] = []
    buf = b""
    with tempfile.TemporaryFile() as errfile, (_NullProgress() if quiet else make_progress()) as progress:
        task = progress.add_task("Measuring audio loudness", total=duration or None)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errfile)
        try:
            assert proc.stdout is not None
            while chunk := proc.stdout.read(per_second * 60):
                buf += chunk
                n = len(buf) // per_second
                if n:
                    a = np.frombuffer(buf[: n * per_second], dtype="<i2").astype(np.float32).reshape(n, ENERGY_RATE)
                    rms.append(np.sqrt(((a / 32768.0) ** 2).mean(axis=1)))
                    buf = buf[n * per_second:]
                    progress.advance(task, n)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if rc != 0:
            errfile.seek(0)
            raise DetectError(f"ffmpeg failed reading audio: {errfile.read().decode(errors='replace')[-1500:]}")
    if len(buf) >= per_second // 4:  # trailing partial second
        a = np.frombuffer(buf[: len(buf) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        rms.append(np.array([np.sqrt((a**2).mean())]))
    if not rms:
        raise DetectError(f"No audio found in {video}")
    values = np.concatenate(rms)
    return np.maximum(20 * np.log10(np.maximum(values, 1e-6)), SILENCE_DB)


def _energy(p: _Paths, duration: float | None, quiet: bool = False) -> np.ndarray:
    """Per-second loudness in dB, cached in <id>.detect/energy.json (keyed on the video file)."""
    cache = p.cache / "energy.json"
    st = p.video.stat()
    key = {"size": st.st_size, "mtime": int(st.st_mtime), "rate": ENERGY_RATE}
    if cache.exists():
        try:
            data = read_json(cache)
            if data.get("key") == key:
                return np.asarray(data["db"], dtype=np.float64)
        except (OSError, ValueError, KeyError):
            pass
    db = _loudness_db(p.video, duration, quiet)
    write_json_atomic(cache, {"key": key, "db": [round(float(v), 2) for v in db]})
    return db


# --------------------------------------------------------------------------- signal 3: chat

@dataclass
class _Chat:
    ts: np.ndarray        # seconds from video start, sorted
    msgs: list[str]       # same order as ts
    weight: np.ndarray    # per-message weight: 1 + boost for reactions (+ more for "clip it")


# Messages that are a *reaction* to something (laughing, hype, shock, "clip it") say much more
# than ordinary chatter, so they count extra.
_REACTION_RE = re.compile(
    r"\b(kek\w*|lul\w*|omegalul|lmf?ao+|lo+l|ha(ha)+h?|xd+|pog\w*|monka\w*|wtf+|omg+|no+\s*way|holy|"
    r"bro+|w+|l+|sheesh|insane|icant|aware|deadass|nah+|what+|huh+|wait+|yoo+|let'?s\s*go+|gg+|ez+)\b",
    re.I)
_CLIP_RE = re.compile(r"\bclip(ped|\s*it|\s*that|\s*this)?\b", re.I)
_EMOJI_REACT = ("💀", "😂", "🤣", "😭", "😱", "🔥", "😳", "❓", "‼")


def _reaction_weight(msg: str, boost: float) -> float:
    m = msg.strip()
    if not m:
        return 1.0
    if _CLIP_RE.search(m):
        return 1.0 + 2 * boost
    if (_REACTION_RE.search(m) or set(m) <= set("?!.") or any(e in m for e in _EMOJI_REACT)
            or (len(m) >= 4 and m.isupper())):
        return 1.0 + boost
    return 1.0


def _load_chat(path: Path, duration: float, boost: float = 0.0) -> _Chat | None:
    if not path.exists():
        return None
    try:
        data = read_json(path)
    except (OSError, ValueError) as e:
        raise DetectError(f"Could not read chat log {path}: {e}") from None
    if isinstance(data, dict):
        data = data.get("messages") or data.get("comments") or []
    rows: list[tuple[float, str]] = []
    for item in data:
        try:
            if isinstance(item, dict):
                v = item.get("timestamp", item.get("time", item.get("offset")))
                msg = str(item.get("message") or item.get("text") or "")
            else:
                v, msg = item[0], str(item[1]) if len(item) > 1 else ""
            rows.append((float(v), msg))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    if not rows:
        log.warning("Chat log %s has no usable messages; skipping chat signal.", path.name)
        return None
    rows.sort(key=lambda r: r[0])
    arr = np.asarray([r[0] for r in rows], dtype=np.float64)
    inside = (arr >= 0) & (arr <= duration + 1)
    if inside.mean() < 0.5:
        raise DetectError(
            f"Most chat timestamps in {path.name} fall outside the video (0-{duration:.0f}s). "
            "Timestamps must be seconds from the start of the video, not epoch times or milliseconds."
        )
    if not inside.all():
        log.warning("Ignoring %d chat message(s) outside the video's time range.", int((~inside).sum()))
    msgs = [r[1] for r, ok in zip(rows, inside) if ok]
    return _Chat(arr[inside], msgs, np.asarray([_reaction_weight(m, boost) for m in msgs], dtype=np.float64))


def _chat_digest(chat: _Chat, start: float, end: float, delay: float, bucket: float = 5.0,
                 per_bucket: int = 6) -> list[str]:
    """Readable summary of chat in [start, end] (+delay, since chat lags), for the rerank prompt:
    one line per 5 s bucket with the message count and the most repeated messages."""
    from collections import Counter

    if np.searchsorted(chat.ts, end + delay) <= np.searchsorted(chat.ts, start + delay):
        return []
    lines = []
    t = start
    while t < end:
        a = int(np.searchsorted(chat.ts, t + delay))
        b = int(np.searchsorted(chat.ts, t + bucket + delay))
        if b > a:
            c = Counter(" ".join(chat.msgs[k].split())[:40].lower() for k in range(a, b) if chat.msgs[k].strip())
            top = ", ".join(f"{m} x{n}" if n > 1 else m for m, n in c.most_common(per_bucket))
            lines.append(f"[{t:.0f}] {b - a} msgs: {top}")
        t += bucket
    return lines


# --------------------------------------------------------------------------- signal 2: LLM

@dataclass
class _Window:
    start: float
    end: float
    text: str
    n_words: int

    @property
    def key(self) -> str:
        return f"{self.start:.0f}-{self.end:.0f}"


class _Score(BaseModel):
    id: int
    score: float
    category: str = "none"
    peak: float | None = None
    reason: str = ""


_SYSTEM_PROMPT = """You pick moments from long videos and livestreams to cut into short vertical clips (TikTok, YouTube Shorts, Reels).

You get transcript windows of about 30 seconds. For EACH window, rate 0-10 how well it would work as a standalone short clip because it is FUNNY, SHOCKING, or HYPE (excitement, big plays, wins, rage, disbelief).

Calibration:
0-2 filler, routine talk, reading menus, silence
3-4 mildly interesting, needs context
5-6 decent: a clear joke, reaction or notable moment
7-8 strong: most viewers would react
9-10 exceptional, very likely to go viral
Most windows should score below 5. Be strict.

Transcripts are auto-generated and may contain errors. [N] markers give the time in seconds from the start of the video.

For each window return:
- id: the window id
- score: integer 0-10
- category: "funny", "shocking", "hype", or "none"
- peak: time in seconds (within the window) of the single best instant: the punchline, reaction, or reveal
- reason: ONE short line (max 15 words) saying concretely what happens

Return JSON only: {"results": [{"id": ..., "score": ..., "category": ..., "peak": ..., "reason": ...}, ...]} with exactly one result per window."""

_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "window_scores",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "score": {"type": "integer"},
                            "category": {"type": "string", "enum": ["funny", "shocking", "hype", "none"]},
                            "peak": {"type": "number"},
                            "reason": {"type": "string"},
                        },
                        "required": ["id", "score", "category", "peak", "reason"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["results"],
            "additionalProperties": False,
        },
    },
}


def _make_windows(words: list[dict[str, Any]], duration: float, lc: LLMConfig) -> list[_Window]:
    win, stride = lc.window_seconds, lc.stride_seconds
    starts = list(np.arange(0.0, max(duration - win, 0.0) + 1e-6, stride))
    if starts and starts[-1] + win < duration - 1:
        starts.append(max(duration - win, 0.0))
    if not starts:
        starts = [0.0]
    word_starts = [w["start"] for w in words]
    windows = []
    for s in starts:
        e = min(s + win, duration)
        lo, hi = bisect.bisect_left(word_starts, s), bisect.bisect_left(word_starts, e)
        parts: list[str] = []
        next_marker = -1.0
        for w in words[lo:hi]:
            if w["start"] >= next_marker:
                parts.append(f"[{w['start']:.0f}]")
                next_marker = w["start"] + 5
            parts.append(w["word"])
        windows.append(_Window(round(s, 2), round(e, 2), " ".join(parts), hi - lo))
    return windows


def _cache_key(model: str, window: _Window) -> str:
    raw = f"{PROMPT_VERSION}|{model}|{window.text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _parse_reset(value: str | None) -> float:
    """Groq reset headers look like '7.66ms', '3.6s', '1m26.4s'."""
    if not value:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", value):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


class _RateLimiter:
    """Paces requests with Groq's x-ratelimit-* headers so we wait just long enough instead of
    running into 429s and exponential backoff (the free tier allows ~8k tokens/minute)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.remaining: float | None = None
        self.reset_at = 0.0

    def wait_for(self, need: int) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                if self.remaining is None or now >= self.reset_at or self.remaining >= need:
                    if self.remaining is not None:
                        self.remaining -= need  # reserve, so parallel requests don't all go at once
                    return
                wait = self.reset_at - now
            log.debug("Groq token budget low; waiting %.1fs", wait)
            time.sleep(min(wait + 0.2, 30))

    def update(self, headers: Any) -> None:
        try:
            remaining = float(headers.get("x-ratelimit-remaining-tokens"))
        except (TypeError, ValueError):
            return
        with self.lock:
            self.remaining = remaining
            self.reset_at = time.monotonic() + _parse_reset(headers.get("x-ratelimit-reset-tokens"))


_limiter = _RateLimiter()  # shared: the prefetch thread and detect use the same account budget


class _LLMScorer:
    def __init__(self, lc: LLMConfig, meta: dict[str, Any]) -> None:
        key = get_env(lc.api_key_env)
        if not key:
            raise DetectError(
                f"Transcript scoring needs a Groq API key in ${lc.api_key_env}. Get one at "
                f"https://console.groq.com/keys, then in PowerShell: $env:{lc.api_key_env}=\"gsk_...\" "
                f"(or setx {lc.api_key_env} \"gsk_...\" and open a new terminal). "
                f"To run without it, set detect.llm.enabled: false in config.yaml."
            )
        try:
            from groq import Groq
        except ImportError:
            raise DetectError("The 'groq' package is missing. Run: pip install -e .") from None
        self.client = Groq(api_key=key, max_retries=lc.max_retries, timeout=lc.timeout_seconds)
        self.lc = lc
        self.structured = lc.structured_output
        self.context = {"title": meta.get("title"), "channel": meta.get("channel")}
        self._lock = threading.Lock()

    def _request(self, payload: str) -> str:
        return self.request(_SYSTEM_PROMPT, payload, _RESPONSE_SCHEMA)

    def request(self, system: str, payload: str, schema: dict[str, Any]) -> str:
        import groq

        kwargs: dict[str, Any] = {
            "model": self.lc.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": payload}],
            "temperature": self.lc.temperature,
        }
        if self.lc.reasoning_effort and "gpt-oss" in self.lc.model:
            kwargs["reasoning_effort"] = self.lc.reasoning_effort
        # Rough token estimate (prompt chars/3.5 + per-window output + reasoning) for pacing.
        need = int((len(system) + len(payload)) / 3.5) + 80 * payload.count('"id"') + 300

        def call(response_format: dict[str, Any]) -> Any:
            _limiter.wait_for(need)
            raw = self.client.chat.completions.with_raw_response.create(**kwargs, response_format=response_format)
            _limiter.update(raw.headers)
            return raw.parse()

        try:
            if self.structured:
                try:
                    resp = call(schema)
                except groq.BadRequestError as e:
                    if "json_validate_failed" in str(e):
                        # The model's output didn't match the strict schema this time (it happens
                        # with longer, harder prompts); retry this one request in plain JSON mode.
                        log.debug("Strict JSON output failed validation; retrying in JSON mode.")
                        resp = call({"type": "json_object"})
                        return resp.choices[0].message.content or ""
                    if "json_schema" not in str(e) and "response_format" not in str(e):
                        raise
                    log.warning("Model %s rejected strict JSON schema; falling back to JSON mode.", self.lc.model)
                    with self._lock:
                        self.structured = False
                    resp = call({"type": "json_object"})
            else:
                resp = call({"type": "json_object"})
        except groq.AuthenticationError:
            raise DetectError(f"Groq rejected the API key in ${self.lc.api_key_env}.") from None
        except groq.RateLimitError as e:
            raise DetectError(f"Groq rate limit hit after retries ({e}). Progress is cached; rerun later.") from None
        except groq.NotFoundError:
            raise DetectError(f"Groq model '{self.lc.model}' not found. Check detect.llm.model.") from None
        except groq.APIError as e:
            raise DetectError(f"Groq API error: {e}. Progress is cached; rerun to continue.") from None
        return resp.choices[0].message.content or ""

    def score(self, batch: list[tuple[int, _Window]]) -> dict[int, _Score]:
        """Score a batch; retries once for windows the model skipped or garbled."""
        results: dict[int, _Score] = {}
        todo = batch
        for _attempt in range(2):
            payload = json.dumps({
                "video": self.context,
                "windows": [{"id": i, "start": w.start, "end": w.end, "transcript": w.text} for i, w in todo],
            }, ensure_ascii=False)
            content = self._request(payload)
            try:
                items = json.loads(content).get("results", [])
            except (ValueError, AttributeError):
                log.debug("Unparseable LLM response: %s", content[:500])
                items = []
            for item in items if isinstance(items, list) else []:
                try:
                    s = _Score.model_validate(item)
                except ValidationError:
                    continue
                results[s.id] = s
            todo = [(i, w) for i, w in todo if i not in results]
            if not todo:
                break
        if todo:
            log.warning("LLM returned no score for %d window(s); treating them as 0 (not cached).", len(todo))
        return results


class _NullProgress:
    """Stand-in for a rich Progress when running in the background (rich allows only one
    live display at a time, and transcription owns it)."""

    def __enter__(self) -> "_NullProgress":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def add_task(self, *a: Any, **k: Any) -> int:
        return 0

    def advance(self, *a: Any, **k: Any) -> None:
        pass

    def update(self, *a: Any, **k: Any) -> None:
        pass


def _llm_scores(
    windows: list[_Window], cache_path: Path, lc: LLMConfig, meta: dict[str, Any], quiet: bool = False
) -> list[dict[str, Any] | None]:
    """One result dict per window (None = too few words / unscored). Uses and fills the disk cache."""
    cache: dict[str, Any] = {}
    if cache_path.exists():
        try:
            cache = read_json(cache_path)
        except (OSError, ValueError):
            log.warning("LLM cache is corrupt; starting a fresh one.")
    results: list[dict[str, Any] | None] = [None] * len(windows)
    todo: list[tuple[int, _Window]] = []
    for i, w in enumerate(windows):
        if w.n_words < lc.min_words:
            continue
        hit = cache.get(_cache_key(lc.model, w))
        if hit is not None:
            results[i] = hit
        else:
            todo.append((i, w))

    log.log(logging.DEBUG if quiet else logging.INFO, "Transcript windows: %d total, %d cached, %d to score with %s.",
             len(windows), sum(r is not None for r in results), len(todo), lc.model)
    if not todo:
        return results

    scorer = _LLMScorer(lc, meta)
    batches = [todo[k:k + lc.batch_size] for k in range(0, len(todo), lc.batch_size)]
    with (_NullProgress() if quiet else make_progress()) as progress, ThreadPoolExecutor(lc.concurrency) as pool:
        task = progress.add_task("Scoring transcript with LLM", total=len(todo))
        futures = {pool.submit(scorer.score, b): b for b in batches}
        try:
            for fut in as_completed(futures):
                batch = futures[fut]
                scored = fut.result()
                for i, w in batch:
                    s = scored.get(i)
                    if s is None:
                        continue
                    peak = s.peak if s.peak is not None and w.start <= s.peak <= w.end else (w.start + w.end) / 2
                    entry = {
                        "score": max(0.0, min(10.0, float(s.score))),
                        "category": s.category if s.category in ("funny", "shocking", "hype") else "none",
                        "peak": round(peak, 2),
                        "reason": " ".join(s.reason.split())[:200],
                    }
                    results[i] = entry
                    cache[_cache_key(lc.model, w)] = entry
                write_json_atomic(cache_path, cache)  # after every batch, so a crash loses at most one batch
                progress.advance(task, len(batch))
        except BaseException:
            for f in futures:
                f.cancel()
            write_json_atomic(cache_path, cache)
            raise
    return results


# --------------------------------------------------------------------------- rerank (second LLM pass)

RERANK_VERSION = 2

_RERANK_PROMPT = """You are a senior short-form video editor. You choose which moments from a long stream or video become TikTok / YouTube Shorts / Reels clips.

You get several CANDIDATE moments from the same video. For each you see the transcript around it ([N] = seconds from the start of the video), what the live chat was typing at the time (chat lags a few seconds behind the stream and is already aligned for you), and loudness spikes. Chat is the audience: a burst of laughing emotes (KEKW, LUL, LMAO, 💀), "???", "W"/"L", or "clip it" means something really happened, even if the transcript alone looks dull. Audio-only spikes can just be music or sound effects.

Judge each candidate as a STANDALONE short that strangers will watch with no context:
- Is there a clear payoff (joke punchline, fail, rage, shock, big play, wild statement, wholesome moment) inside it?
- Does it make sense without having watched the stream? Does it hook in the first 3 seconds?
- Penalize: routine gameplay talk, reading chat/donations, sponsor reads, menus, "be right back", setups with no payoff, moments that only work with earlier context.

{strictness}
0-2 nothing happens | 3-4 mild, needs context | 5-6 decent clip | 7-8 strong, most viewers react | 9-10 exceptional, likely viral

For EACH candidate return:
- id
- score: integer 0-10
- category: "funny", "shocking", "hype", "wholesome" or "none"
- start: second where the clip should begin (just before the setup, so the payoff makes sense; not mid-sentence)
- end: second where it should end (right after the payoff and the immediate reaction; don't let it drag)
  {aim} Hard limits: {min_len}-{max_len} seconds, inside the shown transcript range.
- title: a punchy 3-8 word title for the short
- reason: ONE line (max 20 words) saying concretely what happens and why it works

Return JSON only: {{"results": [{{"id": ..., "score": ..., "category": ..., "start": ..., "end": ..., "title": ..., "reason": ...}}, ...]}}"""

_RERANK_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "rerank",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "score": {"type": "integer"},
                            "category": {"type": "string",
                                         "enum": ["funny", "shocking", "hype", "wholesome", "none"]},
                            "start": {"type": "number"},
                            "end": {"type": "number"},
                            "title": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["id", "score", "category", "start", "end", "title", "reason"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["results"],
            "additionalProperties": False,
        },
    },
}


# rerank's calibration line per detection sensitivity (config `sensitivity`)
_STRICTNESS = {
    "normal": "Compare the candidates against each other: be strict and spread your scores. Typical streams have "
              "only a few real 8+ moments.",
    "high": "Compare the candidates against each other and spread your scores, but the editor wants MORE clips than "
            "usual from this stream: also give 5+ to genuine first impressions (the streamer seeing or trying "
            "something for the first time: a new game, area, character, feature or reveal), strong honest reactions, "
            "and moments a fan of the streamer would enjoy, even without a big punchline.",
    "max": "The editor wants AS MANY usable clips as possible from this stream (think: a big game launch day). "
           "Anything with a visible reaction, a first impression or first look at something new, a reveal, a funny "
           "line, a fail, a hot take or a story counts: score it 5+ whenever a fan would enjoy watching it. Keep 0-3 "
           "for truly dead moments (menus without talking, loading screens, reading donations, AFK).",
}


class _RerankItem(BaseModel):
    id: int
    score: float
    category: str = "none"
    start: float
    end: float
    title: str = ""
    reason: str = ""


def _transcript_text(words: list[dict[str, Any]], word_starts: list[float], start: float, end: float) -> str:
    lo, hi = bisect.bisect_left(word_starts, start), bisect.bisect_left(word_starts, end)
    parts: list[str] = []
    next_marker = -1.0
    for w in words[lo:hi]:
        if w["start"] >= next_marker:
            parts.append(f"[{w['start']:.0f}]")
            next_marker = w["start"] + 5
        parts.append(w["word"])
    return " ".join(parts) or "(no speech)"


def _rerank(candidates: list[dict[str, Any]], words: list[dict[str, Any]], chat: _Chat | None,
            loud: list[tuple[int, float]], dc: DetectConfig, meta: dict[str, Any], cache_path: Path,
            duration: float, sensitivity: str = "normal") -> dict[int, dict[str, Any]]:
    """LLM verdict per candidate index: {score, category, start, end, title, reason}. Cached."""
    rr, lc = dc.rerank, dc.llm
    word_starts = [w["start"] for w in words]
    items: list[tuple[int, dict[str, Any], str]] = []
    for i, c in enumerate(candidates):
        peak = c["peak"]
        a, b = max(0.0, peak - rr.context_before_seconds), min(duration, peak + rr.context_after_seconds)
        entry: dict[str, Any] = {"id": i, "range": [round(a), round(b)], "signal_peak": round(peak),
                                 "transcript": _transcript_text(words, word_starts, a, b)}
        if chat is not None:
            entry["chat"] = _chat_digest(chat, a, b, dc.chat_delay_seconds) or ["(chat quiet)"]
        spikes = [f"[{t}] +{db:.0f} dB" for t, db in loud if a <= t <= b]
        if spikes:
            entry["loud"] = spikes[:6]
        key_src = json.dumps({k: v for k, v in entry.items() if k != "id"}, sort_keys=True, ensure_ascii=False)
        sens = "" if sensitivity == "normal" else f"{sensitivity}|"  # normal keeps its old cache keys
        key = hashlib.sha256(f"{RERANK_VERSION}|{lc.model}|{rr.min_clip_seconds}|{rr.max_clip_seconds}|"
                             f"{dc.clip_seconds}|{sens}{key_src}"
                             .encode("utf-8")).hexdigest()[:24]
        items.append((i, entry, key))

    cache: dict[str, Any] = {}
    if cache_path.exists():
        try:
            cache = read_json(cache_path)
        except (OSError, ValueError):
            cache = {}
    out: dict[int, dict[str, Any]] = {i: cache[k] for i, _, k in items if k in cache}
    todo = [(i, e, k) for i, e, k in items if i not in out]
    log.info("Reranking %d candidate(s) with %s (%d cached).", len(items), lc.model, len(items) - len(todo))
    if not todo:
        return out

    scorer = _LLMScorer(lc, meta)
    aim = (f"Make it about {dc.clip_seconds:.0f} seconds long: the editor asked for clips of that length."
           if dc.clip_seconds else
           "Aim for 20-40 seconds: tight clips perform best. Go longer only when the setup truly needs it.")
    system = _RERANK_PROMPT.format(aim=aim, min_len=int(rr.min_clip_seconds), max_len=int(rr.max_clip_seconds),
                                   strictness=_STRICTNESS.get(sensitivity, _STRICTNESS["normal"]))
    batches = [todo[k:k + rr.batch_size] for k in range(0, len(todo), rr.batch_size)]

    def run(batch: list[tuple[int, dict[str, Any], str]]) -> list[tuple[int, str, dict[str, Any]]]:
        payload = json.dumps({"video": scorer.context, "candidates": [e for _, e, _ in batch]}, ensure_ascii=False)
        content = scorer.request(system, payload, _RERANK_SCHEMA)
        try:
            raw = json.loads(content).get("results", [])
        except (ValueError, AttributeError):
            raw = []
        got = []
        by_id = {i: (e, k) for i, e, k in batch}
        for r in raw if isinstance(raw, list) else []:
            try:
                it = _RerankItem.model_validate(r)
            except ValidationError:
                continue
            if it.id not in by_id:
                continue
            e, k = by_id[it.id]
            a, b = e["range"]
            s, t = sorted((max(a, it.start), min(b, it.end)))
            got.append((it.id, k, {
                "score": max(0.0, min(10.0, float(it.score))),
                "category": it.category if it.category in ("funny", "shocking", "hype", "wholesome") else "none",
                "start": round(s, 2), "end": round(t, 2),
                "title": " ".join(it.title.split())[:80],
                "reason": " ".join(it.reason.split())[:200],
            }))
        return got

    with make_progress() as progress, ThreadPoolExecutor(lc.concurrency) as pool:
        task = progress.add_task("Reranking candidates with LLM", total=len(todo))
        futures = {pool.submit(run, b): b for b in batches}
        for fut in as_completed(futures):
            try:
                for i, k, v in fut.result():
                    out[i] = v
                    cache[k] = v
            except DetectError as e:
                log.warning("Rerank batch failed (%s); those candidates keep their signal score.", e)
            write_json_atomic(cache_path, cache)
            progress.advance(task, len(futures[fut]))
    return out


def _snap(t: float, words: list[dict[str, Any]], word_starts: list[float], kind: str, radius: float) -> float:
    """Move a clip edge to the nearest pause (gap between words) within +/- radius seconds.
    kind='start' lands just before a word that follows a pause; 'end' just after a word that
    precedes one. Stays put if there's no speech nearby (nothing to cut mid-sentence)."""
    lo = max(0, bisect.bisect_left(word_starts, t - radius) - 1)
    hi = min(len(words), bisect.bisect_right(word_starts, t + radius) + 1)
    best, best_cost = t, float("inf")
    for k in range(lo, hi):
        prev_end = words[k - 1]["end"] if k > 0 else -1e9
        gap = words[k]["start"] - prev_end
        if gap < 0.35:
            continue
        cand = words[k]["start"] - min(0.25, gap / 2) if kind == "start" else prev_end + min(0.4, gap / 2)
        if abs(cand - t) > radius:
            continue
        cost = abs(cand - t) - min(gap, 2.0)  # prefer longer pauses, then closer ones
        if cost < best_cost:
            best, best_cost = cand, cost
    return best


# --------------------------------------------------------------------------- combine

def _signature(dc: DetectConfig, chat_present: bool, transcript_id: Any,
               sensitivity: str = "normal") -> dict[str, Any]:
    d = dc.model_dump(mode="json")
    if sensitivity != "normal":  # (normal leaves the signature as it was, so old results stay valid)
        d["sensitivity"] = sensitivity
    d["llm"] = {k: d["llm"][k] for k in ("enabled", "model", "window_seconds", "stride_seconds", "min_words")}
    d["prompt_version"] = PROMPT_VERSION
    d["rerank_version"] = RERANK_VERSION
    d["chat_present"] = chat_present
    d["transcript"] = transcript_id
    return d


def _apply_length(dc: DetectConfig) -> DetectConfig:
    """Turn detect.clip_seconds into the window around each peak (same before/after ratio) and the
    reranker's length limits (+/-15%), with enough transcript shown for it to pick from."""
    L = dc.clip_seconds
    if not L:
        return dc
    total = dc.pre_seconds + dc.post_seconds or 35.0
    pre, post = L * dc.pre_seconds / total, L * dc.post_seconds / total
    rr = dc.rerank.model_copy(update={
        "min_clip_seconds": max(5.0, round(L * 0.85, 1)),
        "max_clip_seconds": max(10.0, round(L * 1.15, 1)),
        "context_before_seconds": max(dc.rerank.context_before_seconds, pre + 0.3 * L + 5),
        "context_after_seconds": max(dc.rerank.context_after_seconds, post + 0.3 * L + 5),
    })
    return dc.model_copy(update={"pre_seconds": pre, "post_seconds": post, "rerank": rr})


def detect(video_id: str, cfg: Settings, force: bool = False, top: int | None = None) -> DetectResult:
    from .config import tuned

    cfg = tuned(cfg)  # sensitivity: more candidates, lower floors, a more inclusive reranker
    sensitivity = cfg.sensitivity
    dc = cfg.detect.model_copy(update={"top_n": top}) if top else cfg.detect
    p = _paths(cfg, video_id)
    if not p.video.exists():
        raise DetectError(f"No video at {p.video}. Run `clipper ingest <url>` first.")
    transcript: dict[str, Any] | None = read_json(p.transcript) if p.transcript.exists() else None
    if transcript is None and dc.llm.enabled:
        raise DetectError(f"No transcript at {p.transcript}. Run `clipper transcribe {video_id}` first.")
    meta = read_json(p.meta) if p.meta.exists() else {}

    sig = _signature(dc, p.chat.exists(), transcript.get("created_at") if transcript else None, sensitivity)
    if p.out.exists() and not force:
        try:
            existing = read_json(p.out)
            if existing.get("params") == sig:
                log.info("Moments are up to date: %s (use --force to recompute)", p.out)
                return DetectResult(video_id, p.out, existing["moments"], skipped=True)
        except (OSError, ValueError):
            pass
    dc = _apply_length(dc)
    if dc.clip_seconds:
        log.info("Target clip length: %.0f s", dc.clip_seconds)
    if sensitivity != "normal":
        log.info("Sensitivity %s: up to %d moments, min score %.1f.", sensitivity, dc.top_n, dc.min_score)

    duration = media_duration(p.video) or (transcript or {}).get("duration") or meta.get("duration")
    if not duration:
        raise DetectError(f"Could not determine the duration of {p.video}")
    n = int(math.ceil(duration))
    p.cache.mkdir(parents=True, exist_ok=True)

    # --- energy
    db = _energy(p, duration)
    db = np.pad(db, (0, max(0, n - len(db))), constant_values=SILENCE_DB)[:n]
    e_z, e_mean = _rolling_z(db, dc.energy_baseline_seconds, min_std=1.5)
    energy = _moving_max(np.clip(e_z / (2 * dc.energy_spike_z), 0, 1), 1)
    energy_above_db = db - e_mean

    # --- chat: reaction-weighted message rate, shifted back because chat reacts late
    chat_sig = chat_ratio = chat_z = None
    chat = _load_chat(p.chat, duration, dc.chat_reaction_boost)
    if chat is not None:
        counts = np.bincount(np.minimum(chat.ts.astype(int), n - 1), weights=chat.weight, minlength=n)
        shift = int(round(dc.chat_delay_seconds))
        if shift:
            counts = np.concatenate([counts[shift:], np.zeros(shift)])
        rate = _moving_average(counts, int(dc.chat_smooth_seconds))
        chat_z, c_mean = _rolling_z(rate, dc.chat_baseline_seconds, min_std=0.2)
        chat_ratio = rate / np.maximum(c_mean, 0.05)
        # z-score finds bursts; the ratio keeps big bursts in an already-busy chat from being
        # under-rated (their z is diluted by a noisy baseline).
        burst = np.clip((chat_ratio - 1) / 4, 0, 1)
        chat_sig = _moving_max(np.maximum(np.clip(chat_z / (2 * dc.chat_spike_z), 0, 1), burst * 0.8), 1)
        n_react = int((chat.weight > 1).sum())
        log.info("Chat log: %d messages (%.2f msg/s average, %d reactions).",
                 len(chat.ts), len(chat.ts) / duration, n_react)
    else:
        log.info("No chat replay at %s; ranking by transcript + audio only.", p.chat.name)

    # --- llm
    llm = np.zeros(n)
    llm_owner = np.full(n, -1)
    windows: list[_Window] = []
    llm_results: list[dict[str, Any] | None] = []
    if dc.llm.enabled and transcript is not None:
        windows = _make_windows(transcript.get("words", []), duration, dc.llm)
        llm_results = _llm_scores(windows, p.cache / "llm_cache.json", dc.llm, meta)
        t_axis = np.arange(n) + 0.5
        for i, (w, r) in enumerate(zip(windows, llm_results)):
            if not r or r["score"] <= 0:
                continue
            a, b = int(w.start), min(n, int(math.ceil(w.end)))
            v = r["score"] / 10
            bump = v * np.exp(-0.5 * ((t_axis[a:b] - r["peak"]) / LLM_PEAK_SIGMA) ** 2)
            contrib = np.maximum(LLM_PLATEAU * v, bump)
            better = contrib > llm[a:b]
            llm[a:b][better] = contrib[better]
            llm_owner[a:b][better] = i

    # --- combine
    curves = {"llm": llm if dc.llm.enabled and transcript is not None else None,
              "energy": energy, "chat": chat_sig}
    weights = {k: getattr(dc.weights, k) for k, v in curves.items() if v is not None and getattr(dc.weights, k) > 0}
    if not weights:
        raise DetectError("All signal weights are 0 (or their signals are unavailable); nothing to rank by.")
    total_w = sum(weights.values())
    combined = sum(weights[k] / total_w * curves[k] for k in weights)
    smooth = _moving_average(combined, 3)
    log.info("Signals used: %s", ", ".join(f"{k} ({w / total_w:.2f})" for k, w in weights.items()))

    write_json_atomic(p.cache / "signals.json", {
        "weights": {k: w / total_w for k, w in weights.items()},
        **{k: [round(float(x), 3) for x in v] for k, v in curves.items() if v is not None},
        "combined": [round(float(x), 3) for x in smooth],
    })

    # --- pick candidate peaks, merging any whose clip windows overlap into the strongest one.
    # With rerank on we take extra candidates (and a lower floor) and let the LLM choose.
    rr = dc.rerank
    use_rerank = rr.enabled and dc.llm.enabled and transcript is not None and bool(transcript.get("words"))
    n_cand = int(math.ceil(dc.top_n * rr.candidates_factor)) if use_rerank else dc.top_n
    floor = dc.min_score * (0.5 if use_rerank else 1.0)
    span = dc.pre_seconds + dc.post_seconds
    suppressed = np.zeros(n, dtype=bool)
    peaks: list[int] = []
    for t in np.argsort(-smooth, kind="stable"):
        if len(peaks) >= n_cand or smooth[t] * 10 < floor:
            break
        if suppressed[t]:
            continue
        peaks.append(int(t))
        suppressed[max(0, int(t - span)): min(n, int(t + span) + 1)] = True

    words = (transcript or {}).get("words", [])
    word_starts = [w["start"] for w in words]
    candidates = []
    for t in peaks:
        start, end = t - dc.pre_seconds, t + dc.post_seconds
        if start < 0:
            start, end = 0.0, min(duration, end - start)
        if end > duration:
            start, end = max(0.0, start - (end - duration)), duration
        lo, hi = max(0, t - 3), min(n, t + 4)

        owner = int(llm_owner[t])
        r = llm_results[owner] if owner >= 0 else None
        spike_db = float(energy_above_db[lo:hi].max())
        reasons = [r["reason"]] if r and r.get("reason") else []
        if float(e_z[lo:hi].max()) >= dc.energy_spike_z:
            reasons.append(f"audio spike +{spike_db:.1f} dB over baseline")
        if chat_z is not None and float(chat_z[lo:hi].max()) >= dc.chat_spike_z:
            reasons.append(f"chat {float(chat_ratio[lo:hi].max()):.1f}x usual rate")
        candidates.append({
            "start": float(start), "end": float(end), "peak": float(t),
            "signal_score": round(float(smooth[t]) * 10, 2),
            "signals": {
                "llm": round(float(llm[t]) * 10, 2) if curves["llm"] is not None else None,
                "energy": round(float(energy[t]) * 10, 2),
                "chat": round(float(chat_sig[t]) * 10, 2) if chat_sig is not None else None,
            },
            "category": r["category"] if r else "none",
            "reason": "; ".join(reasons) or "loudness/chat peak",
            "signal_reasons": reasons[1:] if r and r.get("reason") else reasons,
            "llm_window": [windows[owner].start, windows[owner].end] if owner >= 0 else None,
            "audio_above_baseline_db": round(spike_db, 1),
            "title": None,
            "rerank": None,
        })

    # --- rerank: the LLM compares candidates with transcript + chat + loudness context
    if use_rerank and candidates:
        loud_t = np.where(e_z >= dc.energy_spike_z)[0]
        loud = [(int(t), float(energy_above_db[t])) for t in loud_t]
        try:
            verdicts = _rerank(candidates, words, chat, loud, dc, meta, p.cache / "rerank_cache.json", duration,
                               sensitivity)
        except DetectError as e:
            log.warning("Rerank skipped (%s); using signal scores only.", e)
            verdicts = {}
        for i, c in enumerate(candidates):
            v = verdicts.get(i)
            if not v:
                c["score"] = c["signal_score"]
                continue
            c["rerank"] = v["score"]
            c["score"] = round(rr.weight * v["score"] + (1 - rr.weight) * c["signal_score"], 2)
            c["category"] = v["category"] if v["category"] != "none" else c["category"]
            c["title"] = v["title"] or None
            if v["reason"]:
                c["reason"] = "; ".join([v["reason"], *c["signal_reasons"]])
            s, e = v["start"], v["end"]
            if rr.min_clip_seconds - 1 <= e - s <= rr.max_clip_seconds + 1:
                c["start"], c["end"] = s, e
                if not s <= c["peak"] <= e:  # keep the punch zoom inside the clip
                    c["peak"] = min(max(c["peak"], s + 1), e - 1)
        candidates.sort(key=lambda c: -c["score"])
    else:
        for c in candidates:
            c["score"] = c["signal_score"]

    # Rerank may move clips; drop any that now overlap a better one, then apply the floor.
    chosen: list[dict[str, Any]] = []
    for c in candidates:
        if len(chosen) >= dc.top_n:
            break
        if c["score"] < dc.min_score:
            continue
        if any(c["start"] < o["end"] - 3 and o["start"] < c["end"] - 3 for o in chosen):
            continue
        chosen.append(c)

    moments = []
    for rank, c in enumerate(chosen, 1):
        start, end = c["start"], c["end"]
        if dc.snap_to_pauses and words:
            start = max(0.0, _snap(start, words, word_starts, "start", 2.5))
            end = min(duration, _snap(end, words, word_starts, "end", 2.5))
            if end - start < 5:
                start, end = c["start"], c["end"]
            elif dc.clip_seconds and abs((end - start) - dc.clip_seconds) > 0.15 * dc.clip_seconds:
                start, end = c["start"], c["end"]  # the pause snap would miss the asked-for length
        peak = min(max(c["peak"], start), end)
        a, b = bisect.bisect_left(word_starts, start), bisect.bisect_left(word_starts, end)
        moments.append({
            "rank": rank,
            "start": round(start, 2),
            "end": round(end, 2),
            "peak": float(peak),
            "duration": round(end - start, 2),
            "score": round(c["score"], 2),
            "signal_score": c["signal_score"],
            "rerank": c["rerank"],
            "signals": c["signals"],
            "category": c["category"],
            "title": c["title"],
            "reason": c["reason"],
            "llm_window": c["llm_window"],
            "audio_above_baseline_db": c["audio_above_baseline_db"],
            "text": " ".join(w["word"] for w in words[a:b]),
        })

    out = {
        "video_id": video_id,
        "title": meta.get("title"),
        "duration": duration,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "signals_used": list(weights),
        "params": sig,
        "moments": moments,
    }
    write_json_atomic(p.out, out)
    log.info("Wrote %s (%d moments)", p.out, len(moments))
    if len(moments) < dc.top_n:
        log.warning("Only %d moment(s) scored at least detect.min_score=%.1f (best: %.1f). "
                    "For more clips, use --sensitivity high (or max), or lower min_score in config.yaml.",
                    len(moments), dc.min_score, max((c["score"] for c in candidates), default=0.0))
    return DetectResult(video_id, p.out, moments)


# --------------------------------------------------------------------------- pipeline overlap

class Prefetch(threading.Thread):
    """Runs the cheap/remote parts of detect *while transcription is still running*:
    measures loudness up front, then scores transcript windows with the LLM as each transcript
    chunk finishes. Results land in the same caches detect uses, so by the time detect runs
    almost everything is already done. The LLM step is network-bound and transcription is
    CPU-bound, so they overlap almost perfectly (and the free Groq tier's ~8k tokens/minute
    limit stops mattering for anything but very short videos).

    Usage: start() before transcribe(); finish() after it returns (waits for the batch in flight).
    Failures are logged at debug level only; detect itself reports problems properly.
    """

    def __init__(self, video_id: str, cfg: Settings) -> None:
        super().__init__(name="detect-prefetch", daemon=True)
        self.video_id = video_id
        self.cfg = cfg
        self.done = threading.Event()
        self.windows_scored = 0

    def finish(self, timeout: float | None = 120) -> None:
        """Signal that transcription is done and wait (Ctrl+C-interruptible on Windows)."""
        self.done.set()
        deadline = None if timeout is None else time.monotonic() + timeout
        if self.is_alive():
            log.info("Waiting for the last LLM scores (Groq rate limit)...")
        while self.is_alive() and (deadline is None or time.monotonic() < deadline):
            self.join(0.5)

    def run(self) -> None:
        try:
            self._run()
        except Exception as e:  # never break the pipeline; detect will redo whatever is missing
            log.debug("Prefetch stopped: %s", e, exc_info=True)

    def _run(self) -> None:
        p = _paths(self.cfg, self.video_id)
        lc = self.cfg.detect.llm
        if p.out.exists():
            return  # detect output exists; detect will decide whether it's up to date
        p.cache.mkdir(parents=True, exist_ok=True)
        _energy(p, media_duration(p.video), quiet=True)
        if not lc.enabled or not get_env(lc.api_key_env):
            return
        meta = read_json(p.meta) if p.meta.exists() else {}
        work = self.cfg.paths.transcripts_dir / f"{self.video_id}.work"
        scored_upto = 0
        while True:
            last_pass = self.done.is_set()
            plan_path = work / "plan.json"
            if plan_path.exists():
                plan = read_json(plan_path)
                chunks = plan["chunks"]
                ready = 0  # contiguous finished chunks from the start
                for c in chunks:
                    if not (work / f"chunk_{c['index']:04d}.json").exists():
                        break
                    ready += 1
                if ready > scored_upto:
                    words: list[dict[str, Any]] = []
                    for c in chunks[:ready]:
                        data = read_json(work / f"chunk_{c['index']:04d}.json")
                        words += [w for s in data["segments"] for w in s["words"]]
                    covered = plan["duration"] if ready == len(chunks) else chunks[ready - 1]["end"]
                    windows = [w for w in _make_windows(words, plan["duration"], lc) if w.end <= covered + 1e-6]
                    _llm_scores(windows, p.cache / "llm_cache.json", lc, meta, quiet=True)
                    self.windows_scored = len(windows)
                    scored_upto = ready
                    log.debug("Prefetch: LLM scores cached up to %.0fs (%d windows)", covered, len(windows))
                if ready == len(chunks):
                    return
            if last_pass:
                return
            self.done.wait(5)
