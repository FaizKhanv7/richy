"""Stage 2: word-level transcript with faster-whisper (CPU, int8).

Input:   data/raw/<video_id>.mp4
Output:  data/transcripts/<video_id>.json
Work:    data/transcripts/<video_id>.work/
           audio.wav         16 kHz mono PCM (deleted at the end unless transcribe.keep_audio)
           plan.json         chunk boundaries + the settings they were made with
           chunk_0000.json   one finished chunk (written atomically)

Resumability: each finished chunk is written atomically, so after a crash or Ctrl+C a rerun
skips every chunk that already has a JSON file. If the transcription settings change, the
old chunks are discarded because they'd be inconsistent with the new ones.

Chunking: the audio is cut roughly every `chunk_minutes`, snapped to the quietest point
within +/- `boundary_search_seconds` so cuts rarely land mid-word. Each chunk is decoded with
`chunk_padding_seconds` of extra context on each side, and a word belongs to the chunk whose
window contains its start time, so the padding never produces duplicates.
"""

from __future__ import annotations

import logging
import shutil
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import Settings, TranscribeConfig
from .utils import RichyError, make_progress, media_duration, read_json, run_ffmpeg, write_json_atomic

log = logging.getLogger("richy.transcribe")

SAMPLE_RATE = 16000
PLAN_VERSION = 1


class TranscribeError(RichyError):
    pass


@dataclass
class TranscribeResult:
    video_id: str
    transcript_path: Path
    chunks_total: int
    chunks_transcribed: int
    skipped: bool = False


@dataclass(frozen=True)
class _Paths:
    video: Path
    final: Path
    work: Path
    audio: Path
    plan: Path

    def chunk(self, index: int) -> Path:
        return self.work / f"chunk_{index:04d}.json"


def _paths(cfg: Settings, video_id: str) -> _Paths:
    tdir = cfg.paths.transcripts_dir
    work = tdir / f"{video_id}.work"
    return _Paths(
        video=cfg.paths.raw_dir / f"{video_id}.mp4",
        final=tdir / f"{video_id}.json",
        work=work,
        audio=work / "audio.wav",
        plan=work / "plan.json",
    )


# --------------------------------------------------------------------------- audio

def _wav_duration(path: Path) -> float | None:
    """Duration of a valid 16 kHz mono 16-bit wav, else None."""
    try:
        with wave.open(str(path), "rb") as wf:
            if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) != (1, 2, SAMPLE_RATE):
                return None
            return wf.getnframes() / SAMPLE_RATE
    except (wave.Error, EOFError, OSError):
        return None


def _ensure_audio(p: _Paths) -> float:
    """Extract 16 kHz mono wav from the video (once). Returns its duration in seconds."""
    if p.audio.exists():
        dur = _wav_duration(p.audio)
        if dur:
            return dur
        log.warning("Existing %s is unreadable; re-extracting.", p.audio.name)

    p.work.mkdir(parents=True, exist_ok=True)
    tmp = p.work / "audio.tmp.wav"
    run_ffmpeg(
        ["-i", str(p.video), "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-c:a", "pcm_s16le", str(tmp)],
        description="Extracting audio (16 kHz mono)",
        duration=media_duration(p.video),
    )
    tmp.replace(p.audio)
    dur = _wav_duration(p.audio)
    if not dur:
        raise TranscribeError(f"Extracted audio is empty or invalid: {p.audio}. Does the video have an audio track?")
    return dur


def _read_audio(wf: wave.Wave_read, start: float, end: float) -> np.ndarray:
    """Read [start, end) seconds as float32 in [-1, 1] without loading the whole file."""
    a = max(0, int(start * SAMPLE_RATE))
    b = min(wf.getnframes(), int(end * SAMPLE_RATE))
    if b <= a:
        return np.zeros(0, dtype=np.float32)
    wf.setpos(a)
    return np.frombuffer(wf.readframes(b - a), dtype="<i2").astype(np.float32) / 32768.0


def _quietest_point(wf: wave.Wave_read, target: float, search: float, duration: float) -> float:
    """Time of the lowest-energy ~200 ms stretch within target +/- search."""
    if search <= 0:
        return target
    lo, hi = max(0.0, target - search), min(duration, target + search)
    audio = _read_audio(wf, lo, hi)
    frame = SAMPLE_RATE // 50  # 20 ms
    n = len(audio) // frame
    if n < 10:
        return target
    energy = (audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
    smooth = np.convolve(energy, np.ones(10) / 10, mode="same")  # ~200 ms window
    # Tie-break toward the nominal target so silent stretches don't drift the cut.
    dist = np.abs((np.arange(n) + 0.5) * frame / SAMPLE_RATE + lo - target)
    best = int(np.lexsort((dist, np.round(smooth, 10)))[0])
    return lo + (best + 0.5) * frame / SAMPLE_RATE


def _plan_boundaries(audio: Path, duration: float, tc: TranscribeConfig) -> list[tuple[float, float]]:
    chunk_s = tc.chunk_minutes * 60
    min_tail = chunk_s * 0.25  # don't leave a tiny last chunk; fold it into the previous one
    bounds = [0.0]
    with wave.open(str(audio), "rb") as wf:
        while True:
            target = bounds[-1] + chunk_s
            if duration - target < min_tail:
                break
            cut = _quietest_point(wf, target, min(tc.boundary_search_seconds, chunk_s / 4), duration)
            bounds.append(max(cut, bounds[-1] + 1.0))
    bounds.append(duration)
    return [(round(a, 3), round(b, 3)) for a, b in zip(bounds, bounds[1:])]


# --------------------------------------------------------------------------- plan

def _signature(tc: TranscribeConfig) -> dict[str, Any]:
    """Settings that affect chunk output. If any change, existing chunks are discarded."""
    return tc.model_dump(
        mode="json",
        include={"model", "compute_type", "language", "beam_size", "batched", "batch_size", "vad_filter",
                 "condition_on_previous_text", "carry_prompt", "chunk_minutes",
                 "boundary_search_seconds", "chunk_padding_seconds"},
    )


def _load_plan(p: _Paths, tc: TranscribeConfig) -> dict[str, Any] | None:
    if not p.plan.exists():
        return None
    try:
        plan = read_json(p.plan)
    except (OSError, ValueError):
        log.warning("plan.json is corrupt; starting over.")
        plan = None
    if plan and plan.get("version") == PLAN_VERSION and plan.get("signature") == _signature(tc):
        return plan
    if plan:
        log.warning("Transcription settings changed since the last run; discarding %d old chunk(s).",
                    len(list(p.work.glob("chunk_*.json"))))
    for f in p.work.glob("chunk_*.json"):
        f.unlink()
    p.plan.unlink(missing_ok=True)
    return None


def _chunk_done(path: Path, index: int) -> bool:
    if not path.exists():
        return False
    try:
        return read_json(path).get("index") == index
    except (OSError, ValueError):
        log.warning("%s is corrupt; it will be redone.", path.name)
        return False


# --------------------------------------------------------------------------- whisper

def _load_model(tc: TranscribeConfig) -> Any:
    from faster_whisper import WhisperModel  # heavy import; only when actually needed

    log.info("Loading faster-whisper '%s' (%s, %s); the first run downloads the model...",
             tc.model, tc.device, tc.compute_type)
    try:
        return WhisperModel(
            tc.model,
            device=tc.device,
            compute_type=tc.compute_type,
            cpu_threads=tc.cpu_threads,
            download_root=str(tc.model_dir) if tc.model_dir else None,
        )
    except Exception as e:  # network errors, bad model names, missing VC++ runtime, ...
        raise TranscribeError(f"Could not load whisper model '{tc.model}': {e}") from e


def _transcribe_chunk(
    model: Any,
    wf: wave.Wave_read,
    index: int,
    start: float,
    end: float,
    duration: float,
    tc: TranscribeConfig,
    language: str | None,
    prompt: str | None,
    on_progress: Callable[[float], None],
) -> dict[str, Any]:
    a_start = max(0.0, start - tc.chunk_padding_seconds)
    a_end = min(duration, end + tc.chunk_padding_seconds)
    audio = _read_audio(wf, a_start, a_end)

    if tc.batched:
        # Splits the chunk into speech segments (VAD) and decodes several at once: much better
        # CPU utilization than one sequential decode. (Each segment is decoded independently,
        # so condition_on_previous_text doesn't apply here.)
        from faster_whisper import BatchedInferencePipeline

        segments, info = BatchedInferencePipeline(model=model).transcribe(
            audio,
            language=language,
            task="transcribe",
            batch_size=tc.batch_size,
            beam_size=tc.beam_size,
            word_timestamps=True,
            initial_prompt=prompt or None,
        )
    else:
        segments, info = model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=tc.beam_size,
            word_timestamps=True,
            vad_filter=tc.vad_filter,
            condition_on_previous_text=tc.condition_on_previous_text,
            initial_prompt=prompt or None,
        )

    out: list[dict[str, Any]] = []
    for seg in segments:  # generator: decoding happens as we iterate
        on_progress(a_start + seg.end)
        raw_words = []
        for w in seg.words or []:
            ws, we = a_start + w.start, a_start + w.end
            if start <= ws < end and w.word.strip():  # this chunk owns words that *start* in its window
                raw_words.append((w.word, ws, we, w.probability))
        if not raw_words:
            continue
        words = [{"word": t.strip(), "start": round(s, 3), "end": round(e, 3), "probability": round(pr, 3)}
                 for t, s, e, pr in raw_words]
        out.append({
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "text": "".join(t for t, *_ in raw_words).strip(),
            "avg_logprob": round(seg.avg_logprob, 4),
            "no_speech_prob": round(seg.no_speech_prob, 4),
            "words": words,
        })

    return {
        "index": index,
        "start": start,
        "end": end,
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "segments": out,
    }


def _tail_text(chunk_path: Path, max_chars: int = 200) -> str | None:
    try:
        text = " ".join(s["text"] for s in read_json(chunk_path)["segments"])
    except (OSError, ValueError, KeyError):
        return None
    return text[-max_chars:].strip() or None


# --------------------------------------------------------------------------- public API

def transcribe(video_id: str, cfg: Settings, force: bool = False) -> TranscribeResult:
    tc = cfg.transcribe
    p = _paths(cfg, video_id)
    if not p.video.exists():
        available = sorted(x.stem for x in cfg.paths.raw_dir.glob("*.mp4"))
        hint = f" Available: {', '.join(available)}" if available else " Run `clipper ingest <url>` first."
        raise TranscribeError(f"No video at {p.video}.{hint}")

    if force:
        shutil.rmtree(p.work, ignore_errors=True)
        p.final.unlink(missing_ok=True)
    if p.final.exists():
        log.info("Already transcribed: %s (use --force to redo)", p.final)
        return TranscribeResult(video_id, p.final, 0, 0, skipped=True)
    p.work.mkdir(parents=True, exist_ok=True)

    plan = _load_plan(p, tc)
    if plan is None:
        duration = _ensure_audio(p)
        chunks = _plan_boundaries(p.audio, duration, tc)
        plan = {
            "version": PLAN_VERSION,
            "video_id": video_id,
            "duration": duration,
            "signature": _signature(tc),
            "language": tc.language,
            "chunks": [{"index": i, "start": a, "end": b} for i, (a, b) in enumerate(chunks)],
        }
        write_json_atomic(p.plan, plan)

    chunks = plan["chunks"]
    duration = plan["duration"]
    pending = [c for c in chunks if not _chunk_done(p.chunk(c["index"]), c["index"])]
    done_s = sum(c["end"] - c["start"] for c in chunks if c not in pending)
    log.info("%s: %.1f min of audio in %d chunk(s); %d already done.",
             video_id, duration / 60, len(chunks), len(chunks) - len(pending))

    if pending:
        audio_dur = _ensure_audio(p)
        if abs(audio_dur - duration) > 1.0:
            raise TranscribeError(
                f"Audio length ({audio_dur:.1f}s) doesn't match the saved plan ({duration:.1f}s); "
                f"the video probably changed. Rerun with --force."
            )
        model = _load_model(tc)

        with wave.open(str(p.audio), "rb") as wf, make_progress() as progress:
            task = progress.add_task("Transcribing", total=duration, completed=done_s)
            for c in pending:
                i, start, end = c["index"], c["start"], c["end"]
                progress.update(task, description=f"Transcribing chunk {i + 1}/{len(chunks)}")
                prompt = _tail_text(p.chunk(i - 1)) if tc.carry_prompt and i > 0 else None
                base = done_s

                def on_progress(t: float, base: float = base, start: float = start, end: float = end) -> None:
                    progress.update(task, completed=base + max(0.0, min(t, end) - start))

                result = _transcribe_chunk(model, wf, i, start, end, duration, tc,
                                           plan.get("language"), prompt, on_progress)
                write_json_atomic(p.chunk(i), result)
                done_s += end - start
                progress.update(task, completed=done_s)

                if not plan.get("language") and result["segments"]:
                    plan["language"] = result["language"]
                    write_json_atomic(p.plan, plan)
                    log.info("Detected language '%s' (p=%.2f); locking it for the remaining chunks.",
                             result["language"], result["language_probability"])

    transcript = _merge(video_id, plan, [read_json(p.chunk(c["index"])) for c in chunks], tc)
    write_json_atomic(p.final, transcript)
    if not tc.keep_audio:
        p.audio.unlink(missing_ok=True)
    log.info("Wrote %s (%d words, %d segments)", p.final, len(transcript["words"]), len(transcript["segments"]))
    return TranscribeResult(video_id, p.final, len(chunks), len(pending))


def _merge(video_id: str, plan: dict[str, Any], chunk_results: list[dict[str, Any]],
           tc: TranscribeConfig) -> dict[str, Any]:
    segments = [s for c in sorted(chunk_results, key=lambda c: c["index"]) for s in c["segments"]]
    language = plan.get("language") or next((c["language"] for c in chunk_results if c["segments"]), None)
    return {
        "video_id": video_id,
        "model": tc.model,
        "compute_type": tc.compute_type,
        "language": language,
        "duration": plan["duration"],
        "chunks": len(chunk_results),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "segments": segments,
        # Flat list for convenience (subtitle rendering / detection); same objects as in segments.
        "words": [w for s in segments for w in s["words"]],
    }


# --------------------------------------------------------------------------- single window

def transcribe_window(model: Any, video: Path, start: float, end: float, beam_size: int = 5,
                      language: str | None = None) -> list[dict[str, Any]]:
    """Word timestamps for just [start, end] of a video (absolute times). Used to re-transcribe
    clips with a better model when the full pass used a fast draft model."""
    import subprocess

    from .utils import require_binary

    a, b = max(0.0, start - 0.5), end + 0.5
    proc = subprocess.run(
        [require_binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{a:.3f}",
         "-t", f"{b - a:.3f}", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True,
    )
    audio = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
    if not audio.size:
        return []
    # Batched decoding: each speech segment is decoded on its own at temperature 0. The plain
    # sequential decode loops on repetitive yelling ("come on, come on, ...") and then falls back
    # to random sampling, which sometimes returns a single junk word for the whole clip.
    from faster_whisper import BatchedInferencePipeline

    segments, _info = BatchedInferencePipeline(model=model).transcribe(
        audio, language=language, beam_size=beam_size, word_timestamps=True, batch_size=8)
    return [{"word": w.word.strip(), "start": round(a + w.start, 3), "end": round(a + w.end, 3),
             "probability": round(w.probability, 3)}
            for s in segments for w in (s.words or []) if w.word.strip()]
