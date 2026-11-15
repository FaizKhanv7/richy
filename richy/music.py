"""Background music for advanced edits, picked per beat by mood.

For a beat with mood e.g. "rage", richy uses (first that exists)
    1. a random file from assets/music/rage/        <- drop your own tracks here (.mp3/.wav/...)
    2. a built-in loop synthesized once into assets/music/.builtin/rage.vN.wav
       (render.advanced.music.builtin: false turns these off)

Moods: funny, hype, rage, tense, wholesome, calm. "calm" beats get no music unless
render.advanced.music.calm is on: a quiet stretch before the drop makes the drop hit harder.

The built-in loops are simple stand-ins (like the built-in sound effects) so the feature works
out of the box. Real edits use real tracks: phonk / drill for rage, trap for hype, goofy
pizzicato / kazoo for funny, suspense strings for tense. Only use music you have the rights to.
"""

from __future__ import annotations

import logging
import math
import random
import threading
from pathlib import Path
from typing import Any

from .config import MOODS, MusicConfig
from .sfx import SR, _additive, _bell, _t

log = logging.getLogger("richy.music")

MUSIC_EXTS = (".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus")
BUILTIN_VERSION = 2
_lock = threading.Lock()
_warned = False


def track_for(mood: str, mc: MusicConfig, music_dir: Path, key: str) -> Path | None:
    """The track for a beat of `mood` (the same one for the same `key`), or None for no music."""
    global _warned
    if not mc.enabled or mood not in MOODS or (mood == "calm" and not mc.calm):
        return None
    folder = music_dir / mood
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in MUSIC_EXTS) if folder.is_dir() else []
    if files:
        return random.Random(f"{key}|{mood}").choice(files)
    if not mc.builtin:
        return None
    if not _warned:
        _warned = True
        log.info("Using built-in stand-in music. For real tracks, drop files into %s\\<mood>\\ "
                 "(funny, hype, rage, tense, wholesome).", music_dir)
    return _builtin(mood, music_dir)


def _builtin(mood: str, music_dir: Path) -> Path:
    out = music_dir / ".builtin" / f"{mood}.v{BUILTIN_VERSION}.wav"
    with _lock:
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            _write_loop(out, LOOPS[mood]())
    return out


def _write_loop(path: Path, x: Any) -> None:
    """Every loop at the same loudness (RMS -18 dBFS), soft-limited, as 16-bit stereo."""
    import wave

    np = _np()
    x = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x ** 2))) or 1.0
    x = np.tanh(x * (10 ** (-18 / 20) / rms) * 1.4) / 1.4  # gentle soft clip on the peaks
    st = np.stack([x, x], axis=1)
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(st, -1, 1) * 32767).astype("<i2").tobytes())
    tmp.replace(path)


# --------------------------------------------------------------------------- synth helpers

def _np() -> Any:
    import numpy as np

    return np


def _place(out: Any, at: float, x: Any) -> None:
    s = int(at * SR)
    e = min(len(out), s + len(x))
    if s < len(out):
        out[s:e] += x[: e - s]


def _kick(punch: float = 1.0, decay: float = 0.28, drive: float = 2.0) -> Any:
    np = _np()
    t = _t(0.5)
    f = 48 + 120 * np.exp(-t / 0.035)
    x = np.sin(2 * math.pi * np.cumsum(f) / SR)
    return np.tanh(drive * x) * np.exp(-t / decay) * np.minimum(1.0, t / 0.002) * punch


def _noise_hit(seconds: float, decay: float, bright: bool = True, seed: int = 0) -> Any:
    np = _np()
    t = _t(seconds)
    n = np.random.default_rng(seed).standard_normal(len(t))
    if bright:  # crude high-pass
        n = n - np.convolve(n, np.ones(6) / 6, "same")
    return n * np.exp(-t / decay)


def _sub(freq: float, seconds: float, drive: float = 1.5, glide_from: float | None = None) -> Any:
    np = _np()
    t = _t(seconds)
    f = freq if glide_from is None else freq + (glide_from - freq) * np.exp(-t / 0.05)
    x = _additive(f, t, [(1, 1.0), (2, 0.35), (3, 0.12)])
    env = np.minimum(1.0, t / 0.004) * np.minimum(1.0, (seconds - t) / 0.03)
    return np.tanh(drive * x) * env


def _pluck(freq: float, seconds: float = 0.25, decay: float = 0.09) -> Any:
    np = _np()
    t = _t(seconds)
    x = _additive(freq, t, [(1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)])
    return x * np.exp(-t / decay) * np.minimum(1.0, t / 0.002)


def _pad(freqs: list[float], seconds: float, level: float = 0.25) -> Any:
    np = _np()
    t = _t(seconds)
    x = sum(_additive(f * d, t, [(1, 1.0), (2, 0.2)]) for f in freqs for d in (0.997, 1.003))
    env = np.minimum(1.0, t / 0.4) * np.minimum(1.0, (seconds - t) / 0.4)
    return x * env * level / max(1, len(freqs))


def _hz(semitones_from_a4: float) -> float:
    return 440.0 * 2 ** (semitones_from_a4 / 12)


def _bars(bpm: float, bars: int) -> tuple[float, float, Any]:
    beat = 60.0 / bpm
    total = beat * 4 * bars
    return beat, total, _np().zeros(int(round(total * SR)))


# --------------------------------------------------------------------------- loops (4 bars each)

def _hype() -> Any:
    """Trap-ish, 150 bpm: 808 kicks with sub, claps on 2 and 4, rolling hats."""
    beat, total, out = _bars(150, 4)
    roots = [-33, -33, -36, -31]  # C2-ish progression in semitones from A4
    for bar in range(4):
        b0 = bar * 4 * beat
        for k in (0.0, 1.5, 2.5):
            _place(out, b0 + k * beat, _kick(0.9))
        _place(out, b0, _sub(_hz(roots[bar]), beat * 1.4, glide_from=_hz(roots[bar] + 12)) * 0.6)
        _place(out, b0 + 2.5 * beat, _sub(_hz(roots[bar]), beat * 1.2) * 0.5)
        for k in (1, 3):
            _place(out, b0 + k * beat, _noise_hit(0.25, 0.06, bright=False, seed=bar + k) * 0.5)
        for h in range(16):
            roll = 2 if (bar == 3 and h >= 12) else 1
            for r in range(roll):
                _place(out, b0 + (h + r / roll) * beat / 4, _noise_hit(0.05, 0.012, seed=h) * 0.18)
    return out


def _rage() -> Any:
    """Phonk-ish, 135 bpm: distorted kick + 808, cowbell riff, dark and aggressive."""
    beat, total, out = _bars(135, 4)
    riff = [0, 0, 3, 0, 5, 3, 0, -2]
    for bar in range(4):
        b0 = bar * 4 * beat
        for k in range(4):
            _place(out, b0 + k * beat, _kick(1.0, decay=0.2, drive=4.0))
        _place(out, b0, _sub(_hz(-38), beat * 3.5, drive=3.0) * 0.55)
        for i, n in enumerate(riff):
            bell = _bell(_hz(n + 3), 0.22, 0.08, ((1.0, 1.0), (1.48, 0.6), (2.0, 0.3)))
            _place(out, b0 + i * beat / 2, _np().tanh(2 * bell) * 0.35)
        for h in range(8):
            _place(out, b0 + h * beat / 2 + beat / 4, _noise_hit(0.04, 0.01, seed=h + 3) * 0.15)
        _place(out, b0 + 1 * beat, _noise_hit(0.3, 0.08, bright=False, seed=bar) * 0.45)
        _place(out, b0 + 3 * beat, _noise_hit(0.3, 0.08, bright=False, seed=bar + 9) * 0.45)
    return out


def _funny() -> Any:
    """Bouncy, 118 bpm: staccato pizzicato melody over an oom-pah bass."""
    beat, total, out = _bars(118, 4)
    melody = [7, 11, 14, 11, 12, 9, 7, None, 5, 9, 12, 9, 7, 4, 2, None,
              7, 11, 14, 16, 14, 11, 12, 9, 7, 5, 4, 2, 0, None, 0, None]
    bass = [-21, -14, -16, -14, -21, -14, -19, -14]
    for i, n in enumerate(melody):
        if n is not None:
            _place(out, i * beat / 2, _pluck(_hz(n - 9), 0.2, 0.06) * 0.45)
    for bar in range(4):
        b0 = bar * 4 * beat
        for k in range(4):
            note = bass[(bar * 2 + k // 2) % len(bass)] + (7 if k % 2 else 0)
            _place(out, b0 + k * beat, _pluck(_hz(note), 0.3, 0.12) * (0.6 if k % 2 == 0 else 0.4))
        _place(out, b0 + 1 * beat, _noise_hit(0.05, 0.015, seed=bar) * 0.12)
        _place(out, b0 + 3 * beat, _noise_hit(0.05, 0.015, seed=bar + 4) * 0.12)
    return out


def _tense() -> Any:
    """Suspense, 70 bpm: low drone, heartbeat pulse, a high tremolo note creeping up."""
    beat, total, out = _bars(70, 2)
    np = _np()
    t = _t(total)
    drone = _additive(_hz(-45), t, [(1, 1.0), (2, 0.4), (3, 0.2), (5, 0.1)])
    drone += _additive(_hz(-45) * 1.006, t, [(1, 0.8), (3, 0.2)])
    out[: len(drone)] += drone[: len(out)] * 0.18
    trem = (0.5 + 0.5 * np.sin(2 * math.pi * 7 * t))
    high = _additive(_hz(15) * (1 + 0.003 * np.sin(2 * math.pi * 5 * t)), t, [(1, 1.0), (2, 0.15)])
    out[: len(t)] += (high * trem * np.minimum(1.0, t / total) * 0.06)[: len(out)]
    for k in range(8):
        _place(out, k * beat, _kick(0.7, decay=0.12, drive=1.2))
        _place(out, k * beat + 0.18, _kick(0.45, decay=0.1, drive=1.2))
    return out


def _wholesome() -> Any:
    """Soft piano-ish arpeggios, 88 bpm: I - V - vi - IV."""
    beat, total, out = _bars(88, 4)
    chords = [[3, 7, 10, 15], [10, 14, 17, 22], [12, 15, 19, 24], [8, 12, 15, 20]]
    piano = ((1.0, 1.0), (2.0, 0.4), (3.0, 0.15), (4.0, 0.06))
    for bar, ch in enumerate(chords):
        b0 = bar * 4 * beat
        _place(out, b0, _pad([_hz(n - 24) for n in ch[:3]], 4 * beat, 0.5))
        for i in range(8):
            n = ch[[0, 1, 2, 3, 2, 1, 2, 3][i]]
            _place(out, b0 + i * beat / 2, _bell(_hz(n - 12), 1.2, 0.5, piano) * 0.3)
        _place(out, b0, _bell(_hz(ch[0] - 24), 2.0, 0.9, piano) * 0.35)
    return out


def _calm() -> Any:
    beat, total, out = _bars(72, 2)
    for bar, ch in enumerate([[0, 4, 7], [-3, 0, 4]]):
        _place(out, bar * 4 * beat, _pad([_hz(n - 12) for n in ch], 4 * beat, 0.6))
    return out


LOOPS = {"hype": _hype, "rage": _rage, "funny": _funny, "tense": _tense, "wholesome": _wholesome, "calm": _calm}
