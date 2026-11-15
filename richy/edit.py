"""Advanced edits (render.edit: advanced): turn a moment into an editor-style short.

Instead of one continuous cut, the clip becomes a sequence of BEATS taken from a wider stretch of
the source (render.advanced.window_*), stitched together:

    hook (optional)  1-3 s flash-forward of the payoff, then rewind ("cold open")
    setup            just enough context
    build            escalation
    payoff           the punchline / fail / reveal / crashout
    reaction         let it breathe

The plan comes from the detect.llm model (Groq), which reads the transcript (as timed phrases),
chat and loudness around the moment. Each beat gets
    mood     -> the music under it (music.py): calm (none), funny, hype, rage, tense, wholesome
    framing  -> cam (full-screen facecam), game (the gameplay), split (cam over gameplay)
Without an API key (or if the call fails) a simple heuristic plan is used instead.

After planning, long silences inside each beat are cut out (jump cuts; render.advanced.tighten_pauses),
unless something loud happens in them. Plans are cached in data/clips/.plans/<id>_<n>.json.

render.py turns the plan into one ffmpeg pass: one input per beat (-ss/-t, so a cold open never
makes ffmpeg buffer the minutes in between), select= for the jump cuts, a framing graph per beat,
concat, then the usual captions / emoji / sound effects plus music, a title box and crashout hits.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import MOODS, AdvancedEditConfig, RenderConfig, Settings
from .utils import RichyError, _child_flags, read_json, require_binary, write_json_atomic

log = logging.getLogger("richy.edit")

PLAN_VERSION = 2
ROLES = ("hook", "setup", "build", "payoff", "reaction", "outro")
FRAMINGS = ("cam", "game", "split")
LOUD_STEP = 0.1  # seconds per loudness sample


class EditError(RichyError):
    pass


# --------------------------------------------------------------------------- plan

@dataclass
class Beat:
    start: float  # seconds in the source video
    end: float
    role: str = "setup"
    mood: str = "calm"
    framing: str = "game"
    keep: list[list[float]] = field(default_factory=list)  # jump cuts: kept [a, b] ranges (source s)

    def ranges(self) -> list[list[float]]:
        return self.keep or [[self.start, self.end]]

    @property
    def duration(self) -> float:
        return sum(b - a for a, b in self.ranges())


@dataclass
class EditPlan:
    beats: list[Beat]
    title: str = ""
    source: str = "llm"  # llm | heuristic
    reason: str = ""

    @property
    def span(self) -> tuple[float, float]:
        return min(b.start for b in self.beats), max(b.end for b in self.beats)

    @property
    def duration(self) -> float:
        return sum(b.duration for b in self.beats)

    def offsets(self) -> list[float]:
        """Output time at which each beat starts."""
        out, t = [], 0.0
        for b in self.beats:
            out.append(t)
            t += b.duration
        return out

    def to_out(self, src_t: float, prefer_late: bool = True) -> float | None:
        """Where source time `src_t` lands in the edit (the later copy when a cold open repeats it)."""
        hits = []
        for b, off in zip(self.beats, self.offsets()):
            acc = off
            for a, e in b.ranges():
                if a <= src_t <= e:
                    hits.append(acc + src_t - a)
                acc += e - a
        if not hits:
            return None
        return hits[-1] if prefer_late else hits[0]

    def remap_words(self, words: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The source's words placed on the edit's timeline (words in a cold open appear twice)."""
        out = []
        for b, off in zip(self.beats, self.offsets()):
            acc = off
            for a, e in b.ranges():
                for w in words:
                    ws, we = float(w["start"]), float(w["end"])
                    mid = (ws + we) / 2
                    if a <= mid < e and w["word"].strip():
                        out.append({**w, "start": acc + max(ws, a) - a, "end": acc + min(we, e) - a})
                acc += e - a
        return out

    def to_json(self) -> dict[str, Any]:
        return {"title": self.title, "source": self.source, "reason": self.reason,
                "duration": round(self.duration, 2), "beats": [asdict(b) for b in self.beats]}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "EditPlan":
        return cls([Beat(**b) for b in d["beats"]], d.get("title", ""), d.get("source", "llm"), d.get("reason", ""))


# --------------------------------------------------------------------------- inputs to the planner

def loudness(video: Path, start: float, end: float) -> list[float]:
    """RMS loudness in dB every LOUD_STEP seconds of [start, end]."""
    import numpy as np

    rate = 8000
    proc = subprocess.run(
        [require_binary("ffmpeg"), "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True, creationflags=_child_flags(),
    )
    n = int(rate * LOUD_STEP)
    a = np.frombuffer(proc.stdout[: len(proc.stdout) // (2 * n) * 2 * n], dtype="<i2").astype(np.float32) / 32768
    if not len(a):
        return []
    rms = np.sqrt((a.reshape(-1, n) ** 2).mean(axis=1))
    return [float(x) for x in np.maximum(20 * np.log10(np.maximum(rms, 1e-6)), -90.0)]


def _phrases(words: list[dict[str, Any]], a: float, b: float) -> list[str]:
    """Transcript as timed phrases (split at pauses), e.g. '[12.3-15.8] no way he did that'."""
    lines, cur = [], []
    for w in words:
        if not (a <= w["start"] < b) or not w["word"].strip():
            continue
        if cur and (w["start"] - cur[-1]["end"] > 0.45 or len(cur) >= 12 or cur[-1]["word"][-1:] in ".?!"):
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return [f"[{p[0]['start']:.1f}-{p[-1]['end']:.1f}] " + " ".join(x["word"].strip() for x in p) for p in lines]


def _loud_moments(loud: list[float], a: float) -> list[str]:
    """Loudest stretches (yelling, explosions) as '[t] +N dB' above the stretch's median."""
    if not loud:
        return []
    import numpy as np

    x = np.asarray(loud)
    med = float(np.median(x))
    step = int(1 / LOUD_STEP)
    per_s = [float(x[i:i + step].max()) for i in range(0, len(x), step)]
    tops = sorted(range(len(per_s)), key=lambda i: -per_s[i])
    out: list[tuple[int, float]] = []
    for i in tops:
        if per_s[i] - med < 8 or len(out) >= 8:
            break
        if all(abs(i - j) > 3 for j, _ in out):
            out.append((i, per_s[i] - med))
    return [f"[{a + i:.0f}] +{d:.0f} dB" for i, d in sorted(out)]


# --------------------------------------------------------------------------- LLM planner

_PLAN_PROMPT = """You are a top short-form video editor (TikTok, YouTube Shorts, Reels). You turn one moment from a livestream into a fast, story-driven vertical edit, the kind that goes viral: stitched-together pieces, not one long continuous clip.

You get the transcript of a stretch of the stream as timed phrases ([start-end] in seconds of the source), what chat typed (chat lags a few seconds), the loudest moments, and the "peak": the instant that made this a clip.

Build the edit as BEATS (pieces of the source, played one after another):
- Tell a story: setup (only the context a stranger needs) -> build (escalation) -> payoff (the punchline, fail, reveal, crashout or big play) -> reaction (let it breathe 1-4 s). Cut everything that doesn't serve that story: filler, repeated lines, reading chat, dead air, tangents. Several short beats beat one long one.
- {cold_open}
- Beats are in chronological order and don't overlap{hook_exception}. Start and end each beat on phrase boundaries from the transcript (use the phrase times). Every beat at least 1.5 s.
- Total length {min_len}-{max_len} seconds, at most {max_beats} beats.
- mood (sets the music under the beat): calm (no music; silence before a drop makes it hit harder), funny, hype (excitement, big plays, wins), rage (crashout, yelling, tilted, losing it), tense (suspense, something is about to happen), wholesome.
- framing: cam (full-screen facecam: reactions, crashouts, faces, talking to chat), game (the gameplay: when what happens on screen is the point), split (facecam over gameplay: both matter). Switch framing where it helps the story (game for the play, cam for the reaction), not on every beat.
- title: the hook title shown at the top of the short, 4-9 words, written like a viral short's title (e.g. "Ron Found Out Typical Gamer Doesn't Curse", "He Didn't Know Chat Could See This"). Concrete, curiosity-driven, no hashtags or emojis, and don't give away a reveal.

Return JSON only: {{"title": "...", "reason": "one line: the story of the edit", "beats": [{{"start": ..., "end": ..., "role": "hook|setup|build|payoff|reaction|outro", "mood": "...", "framing": "..."}}, ...]}}"""

_COLD_OPEN = ("You MAY open with a 1-3 s hook beat (role 'hook') that flashes forward to the most striking instant "
              "of the payoff (a scream, a line, a reaction), then rewind to the setup. Use it when it makes "
              "people stay; skip it when the payoff needs its setup to land.")
_NO_COLD_OPEN = "Don't use a hook beat: start at the setup."

_PLAN_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "edit_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "reason": {"type": "string"},
                "beats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "start": {"type": "number"},
                            "end": {"type": "number"},
                            "role": {"type": "string", "enum": list(ROLES)},
                            "mood": {"type": "string", "enum": list(MOODS)},
                            "framing": {"type": "string", "enum": list(FRAMINGS)},
                        },
                        "required": ["start", "end", "role", "mood", "framing"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["title", "reason", "beats"],
            "additionalProperties": False,
        },
    },
}


def _llm_plan(cfg: Settings, payload: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    from .detect import DetectError, _LLMScorer

    adv = cfg.render.advanced
    system = _PLAN_PROMPT.format(
        cold_open=_COLD_OPEN if adv.cold_open else _NO_COLD_OPEN,
        hook_exception=" (except the opening hook)" if adv.cold_open else "",
        min_len=int(adv.min_seconds), max_len=int(adv.max_seconds), max_beats=adv.max_beats)
    try:
        scorer = _LLMScorer(cfg.detect.llm, meta)
        content = scorer.request(system, json.dumps(payload, ensure_ascii=False), _PLAN_SCHEMA)
        data = json.loads(content)
    except (DetectError, ValueError) as e:
        raise EditError(str(e)) from None
    if not isinstance(data, dict) or not isinstance(data.get("beats"), list):
        raise EditError("the model returned no beats")
    return data


# --------------------------------------------------------------------------- validation & cleanup

def _snap_edges(b: Beat, words: list[dict[str, Any]], lo: float, hi: float) -> None:
    """Don't start or end inside a word; leave a little air."""
    for w in words:
        if w["start"] < b.start < w["end"]:
            b.start = w["start"]
        if w["start"] < b.end < w["end"]:
            b.end = w["end"]
    b.start = max(lo, b.start - 0.08)
    b.end = min(hi, b.end + 0.18)


def _validate(raw: list[dict[str, Any]], adv: AdvancedEditConfig, words: list[dict[str, Any]],
              lo: float, hi: float) -> list[Beat]:
    beats: list[Beat] = []
    for r in raw:
        try:
            s, e = sorted((float(r["start"]), float(r["end"])))
        except (KeyError, TypeError, ValueError):
            continue
        s, e = max(lo, s), min(hi, e)
        if e - s < 1.0:
            continue
        beats.append(Beat(s, e, r.get("role") if r.get("role") in ROLES else "setup",
                          r.get("mood") if r.get("mood") in MOODS else "calm",
                          r.get("framing") if r.get("framing") in FRAMINGS else "game"))
    if not beats:
        return []
    for b in beats:
        _snap_edges(b, words, lo, hi)

    hook = None
    if adv.cold_open and beats[0].role == "hook" and len(beats) > 1:
        hook = beats.pop(0)
        hook.end = min(hook.end, hook.start + 3.5)
    else:
        for b in beats:
            if b.role == "hook":
                b.role = "setup"
    beats.sort(key=lambda b: b.start)
    clean: list[Beat] = []
    for b in beats:  # no overlaps: trim the later one
        if clean and b.start < clean[-1].end:
            b.start = clean[-1].end
        if b.end - b.start >= 1.0:
            clean.append(b)
    beats = clean[: adv.max_beats - (1 if hook else 0)]
    if not beats:
        return []

    if hook:  # the beat the hook flashes forward to: lead into it and let the reaction play
        for i, bt in enumerate(beats):
            if bt.start < hook.end and bt.end > hook.start:
                prev_end = beats[i - 1].end if i else lo
                next_start = beats[i + 1].start if i + 1 < len(beats) else hi
                bt.start = max(prev_end, min(bt.start, hook.start - 1.5))
                bt.end = min(next_start, max(bt.end, hook.end + 2.5))
    return ([hook] if hook else []) + beats


def _set_ranges(b: Beat, rs: list[list[float]]) -> None:
    rs = [r for r in rs if r[1] - r[0] > 0.05]
    if not rs:
        return
    b.start, b.end = rs[0][0], rs[-1][1]
    b.keep = rs if len(rs) > 1 else []


def _trim_start(b: Beat, amount: float, words: list[dict[str, Any]]) -> None:
    rs = [list(r) for r in b.ranges()]
    while amount > 0 and len(rs) > 1 and rs[0][1] - rs[0][0] <= amount:
        amount -= rs[0][1] - rs[0][0]
        rs.pop(0)
    if amount > 0:
        new = rs[0][0] + amount
        # don't start mid-word: skip to the next word that starts after the cut
        nxt = [w["start"] for w in words if w["start"] >= new - 0.05 and w["start"] < rs[0][1] - 1.0]
        rs[0][0] = max(new, (min(nxt) - 0.08) if nxt else new)
    _set_ranges(b, rs)


def _trim_end(b: Beat, amount: float) -> None:
    rs = [list(r) for r in b.ranges()]
    while amount > 0 and len(rs) > 1 and rs[-1][1] - rs[-1][0] <= amount:
        amount -= rs[-1][1] - rs[-1][0]
        rs.pop()
    rs[-1][1] -= amount
    _set_ranges(b, rs)


def fit_length(beats: list[Beat], adv: AdvancedEditConfig, words: list[dict[str, Any]], lo: float,
               hi: float) -> None:
    """Into min_seconds..max_seconds: trim the setup first (from its start), then drop whole
    context beats, then shorten the longest beat; too short -> let the ending and the setup run longer."""
    def total() -> float:
        return sum(b.duration for b in beats)

    while total() > adv.max_seconds + 0.5:
        excess = total() - adv.max_seconds
        ctx = [b for b in beats if b.role in ("setup", "build", "outro")]
        if not ctx:
            break
        victim = ctx[0]
        if victim.duration - excess >= 2.0:
            _trim_start(victim, excess, words)
            break
        if len([b for b in beats if b.role != "hook"]) <= 1:
            break
        beats.remove(victim)
    if total() > adv.max_seconds + 0.5:
        cand = [b for b in beats if b.role != "hook"] or beats
        longest = max(cand, key=lambda b: b.duration)
        _trim_end(longest, min(total() - adv.max_seconds, longest.duration - 2.0))
    if total() < adv.min_seconds - 0.5 and beats:
        last = beats[-1]
        rs = [list(r) for r in last.ranges()]
        rs[-1][1] = min(hi, rs[-1][1] + adv.min_seconds - total())
        _set_ranges(last, rs)
        first = next((b for b in beats if b.role != "hook"), None)
        if first is not None and total() < adv.min_seconds - 0.5:
            i = beats.index(first)
            floor = max((b.end for b in beats[:i] if b.role != "hook"), default=lo)
            rs = [list(r) for r in first.ranges()]
            rs[0][0] = max(floor, rs[0][0] - (adv.min_seconds - total()))
            _set_ranges(first, rs)


def tighten(beats: list[Beat], words: list[dict[str, Any]], loud: list[float], win_start: float,
            adv: AdvancedEditConfig) -> None:
    """Jump cuts: drop speech pauses longer than max_pause_seconds. If something loud happens in
    the pause (gameplay, an explosion, a scream with no words), keep it when it's short, and keep
    only its last ~2 s (what the streamer is about to react to) when it's long."""
    if not adv.tighten_pauses or not words:
        return
    import numpy as np

    x = np.asarray(loud) if loud else None
    quiet = float(np.median(x)) + 6.0 if x is not None and len(x) else None

    def is_quiet(a: float, b: float) -> bool:
        if x is None or quiet is None:
            return True
        i, j = int((a - win_start) / LOUD_STEP), int(math.ceil((b - win_start) / LOUD_STEP))
        seg = x[max(0, i): max(i + 1, j)]
        return not len(seg) or float(seg.max()) < quiet

    for b in beats:
        if b.role == "hook":
            continue
        inside = [w for w in words if b.start <= w["start"] and w["end"] <= b.end and w["word"].strip()]
        keep, cur = [], b.start
        for w1, w2 in zip(inside, inside[1:]):
            gap = float(w2["start"]) - float(w1["end"])
            if gap > adv.max_pause_seconds:
                cut_a, cut_b = float(w1["end"]) + 0.15, float(w2["start"]) - 0.12
                if not is_quiet(cut_a, cut_b):
                    if gap <= 3.0:
                        continue
                    cut_a, cut_b = float(w1["end"]) + 0.3, float(w2["start"]) - 2.0
                if cut_b - cut_a > 0.3 and cut_a - cur >= 0.4:
                    keep.append([round(cur, 3), round(cut_a, 3)])
                    cur = cut_b
        if keep:
            keep.append([round(cur, 3), round(b.end, 3)])
            b.keep = [k for k in keep if k[1] - k[0] >= 0.2]


def _heuristic(moment: dict[str, Any], lo: float, hi: float, adv: AdvancedEditConfig) -> EditPlan:
    """No LLM: the clip's own range, the moment before the peak as setup, the peak and after as
    payoff in a reaction framing, and (optionally) the peak as a cold open."""
    peak = float(moment.get("peak", (lo + hi) / 2))
    a = max(lo, float(moment.get("orig_start", peak - 22)))
    b = min(hi, float(moment.get("orig_end", peak + 8)))
    cat = str(moment.get("category") or "")
    mood = {"funny": "funny", "hype": "hype", "shocking": "tense", "wholesome": "wholesome"}.get(cat, "hype")
    beats = []
    if adv.cold_open and b - a > 12 and peak - 1 > a:
        beats.append(Beat(max(a, peak - 1.0), min(b, peak + 1.8), "hook", mood, "cam"))
    split = min(max(a + 1.5, peak - 2.0), b - 1.5)
    beats.append(Beat(a, split, "setup", "calm", "split"))
    beats.append(Beat(split, b, "payoff", mood, "cam"))
    return EditPlan(beats, title=str(moment.get("title") or ""), source="heuristic",
                    reason="setup, then the peak and the reaction")


def plan_edit(cfg: Settings, video: Path, moment: dict[str, Any], window: tuple[float, float],
              words: list[dict[str, Any]], cache: Path, meta: dict[str, Any] | None = None,
              chat: list[tuple[float, str]] | None = None) -> EditPlan:
    """The beats for `moment`, planned within `window` (source seconds). Cached in `cache`."""
    adv = cfg.render.advanced
    lo, hi = window
    win_words = [w for w in words if lo <= w["start"] < hi]
    loud = loudness(video, lo, hi)
    phrases = _phrases(win_words, lo, hi)
    chat_lines = [f"[{t:.0f}] {m[:80]}" for t, m in (chat or []) if lo <= t <= hi][:150]
    peak = float(moment.get("peak", (lo + hi) / 2))
    payload = {"video": {k: v for k, v in (meta or {}).items() if k in ("title", "channel") and v},
               "range": [round(lo, 1), round(hi, 1)], "peak": round(peak, 1),
               "why_clipped": moment.get("reason") or "", "transcript": phrases or ["(no speech)"]}
    if chat_lines:
        payload["chat"] = chat_lines
    lm = _loud_moments(loud, lo)
    if lm:
        payload["loudest"] = lm

    settings = adv.model_dump(mode="json", include={"min_seconds", "max_seconds", "max_beats", "cold_open"})
    key = hashlib.sha256(json.dumps([PLAN_VERSION, cfg.detect.llm.model, settings, payload], sort_keys=True,
                                    ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
    cached = None
    if cache.exists():
        try:
            d = read_json(cache)
            cached = EditPlan.from_json(d["plan"]) if d.get("key") == key else None
        except (OSError, ValueError, KeyError, TypeError):
            cached = None

    if cached is not None:
        plan = cached
    else:
        plan = None
        if cfg.detect.llm.enabled and len(phrases) >= 2:
            try:
                data = _llm_plan(cfg, payload, meta or {})
                beats = _validate(data["beats"], adv, win_words, lo, hi)
                if beats:
                    plan = EditPlan(beats, " ".join(str(data.get("title") or "").split())[:90], "llm",
                                    " ".join(str(data.get("reason") or "").split())[:200])
                else:
                    log.warning("The edit plan had no usable beats; using a simple plan.")
            except EditError as e:
                log.warning("Couldn't plan the edit with the LLM (%s); using a simple plan.", e)
        if plan is None:
            plan = _heuristic(moment, lo, hi, adv)
        if not plan.title and moment.get("title"):
            plan.title = str(moment["title"])
        write_json_atomic(cache, {"key": key, "plan": plan.to_json(), "payload": payload})

    tighten(plan.beats, win_words, loud, lo, adv)
    fit_length(plan.beats, adv, win_words, lo, hi)
    log.info("Edit plan (%s, %.0f s from %.0f s of source): %s%s", plan.source, plan.duration,
             sum(b.end - b.start for b in plan.beats),
             " | ".join(f"{b.role} {b.start - lo:.0f}-{b.end - lo:.0f}s {b.mood}/{b.framing}"
                        + (f" ({len(b.keep) - 1} cut{'s' if len(b.keep) > 2 else ''})" if len(b.keep) > 1 else "")
                        for b in plan.beats),
             f' | title "{plan.title}"' if plan.title else "")
    return plan


# --------------------------------------------------------------------------- ffmpeg graphs

def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def quantize(plan: EditPlan, fps: int) -> None:
    """Make every beat a whole number of frames long, so video and audio stay in sync however
    many pieces get stitched together."""
    for b in plan.beats:
        rs = b.ranges()
        total = sum(e - a for a, e in rs)
        target = max(1, round(total * fps)) / fps
        rs[-1][1] = round(rs[-1][1] + (target - total), 4)
        if b.keep:
            b.keep = rs
        else:
            b.end = rs[-1][1]


def _select_expr(b: Beat) -> str | None:
    """select=/aselect= expression (beat-local times) for the jump cuts, or None if uncut."""
    if len(b.ranges()) <= 1:
        return None
    return "+".join(f"between(t,{a - b.start:.3f},{e - b.start:.3f})" for a, e in b.ranges())


def beat_inputs(b: Beat, video: Path) -> list[str]:
    return ["-ss", f"{b.start:.3f}", "-t", f"{b.end - b.start:.3f}", "-i", str(video)]


def zoom_expr(fps: int, duration: float, punches: list[float], strength: float, intro: float = 0.0,
              intro_seconds: float = 0.3, hold: float = 0.35) -> str | None:
    T = f"(in/{fps})"
    parts = []
    if intro > 0:
        parts.append(f"if(lt({T},{intro_seconds:.3f}),{intro:.4f}*pow(1-{T}/{intro_seconds:.3f},2),0)")
    for p in punches:
        if strength <= 0 or not 0 <= p < duration:
            continue
        a, c, e = p - 0.1, p + hold, p + hold + 0.35
        parts.append(f"if(between({T},{a:.3f},{p:.3f}),{strength:.4f}*({T}-{a:.3f})/0.1,"
                     f"if(between({T},{p:.3f},{c:.3f}),{strength:.4f},"
                     f"if(between({T},{c:.3f},{e:.3f}),{strength:.4f}*(1-({T}-{c:.3f})/0.35),0)))")
    return "1+" + "+".join(parts) if parts else None


def _zoompan(rc: RenderConfig, z: str | None, src: str, out: str) -> str:
    if not z:
        return f"[{src}]null[{out}]"
    return (f"[{src}]zoompan=z='{z}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":s={rc.width}x{rc.height}:fps={rc.fps}[{out}]")


def _blur_bg(rc: RenderConfig, src: str, out: str, p: str) -> str:
    W, H = rc.width, rc.height
    bw, bh = _even(W / 4), _even(H / 4)
    blur = min(rc.stacked.bg_blur, bw // 4, bh // 4)
    chain = f"scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh}"
    if blur > 0:
        chain += f",boxblur={blur}:2"
    if rc.stacked.bg_darken > 0:
        chain += f",eq=brightness={-rc.stacked.bg_darken:.3f}"
    return f"[{src}]{chain},scale={W}:{H},setsar=1[{out}]"


def frame_game(rc: RenderConfig, src: str, out: str, p: str) -> list[str]:
    """The `render.layout` look (stacked: footage over a blurred copy; crop: 9:16 center crop)."""
    W, H = rc.width, rc.height
    if rc.layout == "crop":
        return [f"[{src}]scale={W}:{H}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H}:x='(iw-ow)*{rc.crop.x_center:.3f}':y='(ih-oh)/2',setsar=1[{out}]"]
    L = rc.stacked
    region, cy, fg_w = _even(H * L.fg_region), H * L.fg_center, _even(W * L.fg_zoom)
    return [
        f"[{src}]split=2[{p}bg][{p}fg]",
        _blur_bg(rc, f"{p}bg", f"{p}bg2", p),
        f"[{p}fg]scale={fg_w}:-2,crop='min(iw,{W})':'min(ih,{region})',setsar=1[{p}fg2]",
        f"[{p}bg2][{p}fg2]overlay=x=(W-w)/2:y='max(0,min(H-h,{cy:.1f}-h/2))'[{out}]",
    ]


def frame_split(rc: RenderConfig, src: str, out: str, p: str, crop: Any) -> list[str]:
    """Facecam on top, gameplay below (the facecam style)."""
    from .styles import split_heights

    fc = rc.facecam
    ht, hb = split_heights(rc, fc.split)
    cw, ch, cx, cy = _even(crop.w), _even(crop.h), int(crop.x), int(crop.y)
    sw, sh = _even(rc.width * fc.gameplay_zoom), _even(hb * fc.gameplay_zoom)
    return [
        f"[{src}]split=2[{p}a][{p}b]",
        f"[{p}a]crop={cw}:{ch}:{cx}:{cy},scale={rc.width}:{ht}:flags=lanczos,setsar=1[{p}top]",
        f"[{p}b]scale={sw}:{sh}:force_original_aspect_ratio=increase,"
        f"crop={rc.width}:{hb}:x='(iw-ow)*{fc.gameplay_x_center:.3f}':y='(ih-oh)/2',setsar=1[{p}bot]",
        f"[{p}top][{p}bot]vstack=inputs=2,setsar=1[{out}]",
    ]


def frame_cam(rc: RenderConfig, src: str, out: str, p: str, crop: Any, zoom: float) -> list[str]:
    """The facecam big: a 4:5 crop around the face, full width, over a blurred copy of itself."""
    W = rc.width
    cw, ch = _even(crop.w / zoom), _even(crop.h / zoom)
    cx, cy = int(crop.x + (crop.w - cw) / 2), int(crop.y + (crop.h - ch) / 2)
    fh = _even(W * ch / cw)
    return [
        f"[{src}]crop={cw}:{ch}:{cx}:{cy},setsar=1,split=2[{p}a][{p}b]",
        _blur_bg(rc, f"{p}a", f"{p}bg", p),
        f"[{p}b]scale={W}:{fh}:flags=lanczos,setsar=1[{p}fg]",
        f"[{p}bg][{p}fg]overlay=x=0:y='(H-h)/2'[{out}]",
    ]


def frame_fullcam(rc: RenderConfig, src: str, out: str, p: str, x_center: float, zoom: float) -> list[str]:
    """The camera fills the whole source frame (just chatting / IRL): a 9:16 crop of it, zoomed."""
    W, H = rc.width, rc.height
    return [f"[{src}]scale={_even(W * zoom)}:{_even(H * zoom)}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H}:x='(iw-ow)*{x_center:.3f}':y='(ih-oh)/2',setsar=1[{out}]"]


# --------------------------------------------------------------------------- audio

def beat_audio(i: int, b: Beat, out: str) -> str:
    fmt = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    sel = _select_expr(b)
    chain = f"[{i}:a]asetpts=PTS-STARTPTS,{fmt}"
    if sel:
        chain += f",aselect='{sel}',asetpts=N/SR/TB"
    d = b.duration
    # tiny fades: no clicks at the cuts
    chain += f",apad=whole_dur={d:.3f},atrim=0:{d:.3f},afade=t=in:d=0.012,afade=t=out:st={max(0.0, d - 0.02):.3f}:d=0.02"
    return f"{chain}[{out}]"


@dataclass
class MusicCue:
    path: Path
    start: float  # output time
    end: float
    mood: str


def music_cues(plan: EditPlan, cfg: Settings, key: str) -> list[MusicCue]:
    """One cue per run of consecutive beats with the same mood (so the track doesn't restart)."""
    from .music import track_for

    mc = cfg.render.advanced.music
    cues: list[MusicCue] = []
    for b, off in zip(plan.beats, plan.offsets()):
        end = off + b.duration
        if cues and cues[-1].mood == b.mood and abs(cues[-1].end - off) < 1e-3:
            cues[-1].end = end
            continue
        path = track_for(b.mood, mc, cfg.paths.music_dir, key)
        if path is not None:
            cues.append(MusicCue(path, off, end, b.mood))
    return cues


def music_graph(cues: list[MusicCue], first_input: int, mc: Any, key: str, out: str) -> tuple[list[str], str]:
    """(-i args, filter graph) laying the cues out on the edit's timeline as one stream `out`."""
    import random

    from .utils import media_duration

    args: list[str] = []
    parts: list[str] = []
    f = mc.fade_seconds
    for k, c in enumerate(cues):
        d = c.end - c.start
        total = media_duration(c.path) or 0.0
        # start somewhere inside longer tracks (seeded: same clip, same spot)
        off = random.Random(f"{key}|{k}").uniform(0, max(0.0, total - d - 5)) if total > d + 10 else 0.0
        args += ["-stream_loop", "-1", "-ss", f"{off:.2f}", "-i", str(c.path)]
        fi, fo = min(f, d / 3), min(f, d / 3)
        parts.append(
            f"[{first_input + k}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=0:{d:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={fi:.3f},afade=t=out:st={max(0.0, d - fo):.3f}:d={fo:.3f},"
            f"adelay={int(round(c.start * 1000))}:all=1[mu{k}]")
    labels = "".join(f"[mu{k}]" for k in range(len(cues)))
    parts.append(f"{labels}amix=inputs={len(cues)}:duration=longest:normalize=0,volume={mc.volume:.3f}[{out}]"
                 if len(cues) > 1 else f"[mu0]volume={mc.volume:.3f}[{out}]")
    return args, ";".join(parts)


# --------------------------------------------------------------------------- title box

def _wrap(text: str, width: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines[:3]


def title_ass(title: str, rc: RenderConfig, duration: float) -> tuple[str, str]:
    """(style line, dialogue line) for a white box with black text at the top of the frame."""
    from .render import _ass_text, _ass_time

    adv = rc.advanced
    text = r"\N".join(_ass_text(line, False) for line in _wrap(title.strip(), adv.title_max_chars))
    end = adv.title_seconds or duration
    font = rc.subtitles.font
    style = (f"Style: Title,{font},{adv.title_font_size},&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,"
             f"-1,0,0,0,100,100,0,0,3,14,0,8,60,60,0,1")
    y = int(rc.height * adv.title_y) - adv.title_font_size // 2
    dlg = (f"Dialogue: 1,{_ass_time(0)},{_ass_time(min(end, duration))},Title,,0,0,0,,"
           f"{{\\an8\\pos({rc.width // 2},{max(10, y)})\\fscx85\\fscy85\\t(0,120,\\fscx100\\fscy100)}}{text}")
    return style, dlg


def add_title(ass: str, title: str, rc: RenderConfig, duration: float) -> str:
    """Insert the title style and event into an ASS script made by render.build_ass."""
    style, dlg = title_ass(title, rc, duration)
    ass = ass.replace("\n\n[Events]", f"\n{style}\n\n[Events]", 1)
    return ass.rstrip("\n") + "\n" + dlg + "\n"


def clean_title(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[#\n\r]", " ", t)).strip(" .")
