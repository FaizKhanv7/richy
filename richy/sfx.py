"""Sound effects on trigger words: "facts" -> ding, "no!" -> buzzer, "what?!" -> boom, ...

Works like the emoji pop-ups: the clip's words are matched against render.sfx.triggers, at most
`max_per_clip` sounds at least `min_gap_seconds` apart, and each one is mixed in at its word.

Sounds: for a trigger named e.g. "correct", richy uses (first that exists)
    1. the trigger's `file` (relative to assets/sfx/)
    2. assets/sfx/correct.wav / .mp3 / .ogg / ...      <- drop your own sound here
    3. a built-in sound synthesized once into assets/sfx/.builtin/correct.wav
       (correct, wrong, boom, cash, airhorn)

Very common words ("no", "what", "yes") are `emphatic_words`: they only trigger when they're
stressed -- ending in ! ? or . , written in CAPS, repeated ("no no"), or followed by a pause --
otherwise every sentence would get a buzzer.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import SfxConfig, SfxTrigger

log = logging.getLogger("richy.sfx")

SFX_EXTS = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
SR = 48000
BUILTIN_VERSION = 3
_lock = threading.Lock()
_warned: set[str] = set()


@dataclass
class SfxHit:
    t: float  # clip-relative time
    name: str
    path: Path
    volume: float
    word: str
    color: str | None = None


def _norm(text: str) -> str:
    return re.sub(r"[^\w']+", "", text.lower()).replace("'", "")


def _emphatic(words: list[dict[str, Any]], i: int) -> bool:
    raw = words[i]["word"].strip()
    letters = re.sub(r"[^A-Za-z]", "", raw)
    if raw[-1:] in "!?." or (len(letters) >= 2 and letters.isupper()):
        return True
    nxt = words[i + 1] if i + 1 < len(words) else None
    if nxt is None or float(nxt["start"]) - float(words[i]["end"]) >= 0.35:
        return True
    return _norm(nxt["word"]) == _norm(raw)  # "no no no"


def pick_sfx(words: list[dict[str, Any]], sc: SfxConfig, duration: float, sfx_dir: Path) -> list[SfxHit]:
    if not sc.enabled or sc.max_per_clip == 0 or not words:
        return []
    phrases = sorted(
        [(tuple(_norm(p) for p in ph.split()), name, trig, False)
         for name, trig in sc.triggers.items() for ph in trig.words]
        + [(tuple(_norm(p) for p in ph.split()), name, trig, True)
           for name, trig in sc.triggers.items() for ph in trig.emphatic_words],
        key=lambda x: -len(x[0]),
    )
    tokens = [_norm(w["word"]) for w in words]
    hits: list[SfxHit] = []
    last = -1e9
    for i, w in enumerate(words):
        t = float(w["start"])
        # not over the intro whoosh, and not cut off at the very end
        if t < 0.6 or t > duration - 0.4 or t - last < sc.min_gap_seconds:
            continue
        for phrase, name, trig, needs_stress in phrases:
            n = len(phrase)
            if not phrase or tuple(tokens[i:i + n]) != phrase:
                continue
            if needs_stress and not _emphatic(words, i + n - 1):
                continue
            path = sound_path(name, trig, sfx_dir)
            if path is None:
                continue
            # the sound lands on the end of the phrase ("let's GO", "oh my GOD")
            at = float(words[i + n - 1]["start"]) + sc.offset_seconds
            hits.append(SfxHit(max(0.0, at), name, path, trig.volume, " ".join(x["word"] for x in words[i:i + n]),
                               trig.color))
            last = t
            break
        if len(hits) >= sc.max_per_clip:
            break
    return hits


def sound_path(name: str, trig: SfxTrigger, sfx_dir: Path) -> Path | None:
    if trig.file:
        p = sfx_dir / trig.file
        if p.exists():
            return p
        if name not in _warned:
            _warned.add(name)
            log.warning("render.sfx.triggers.%s.file not found: %s", name, p)
        return None
    for ext in SFX_EXTS:
        p = sfx_dir / f"{name}{ext}"
        if p.exists():
            return p
    if name in BUILTINS:
        return _builtin(name, sfx_dir)
    if name not in _warned:
        _warned.add(name)
        log.warning("No sound for sfx trigger '%s': drop %s/%s.wav (or .mp3) in.", name, sfx_dir, name)
    return None


# --------------------------------------------------------------------------- built-in sounds

def _builtin(name: str, sfx_dir: Path) -> Path:
    out = sfx_dir / ".builtin" / f"{name}.v{BUILTIN_VERSION}.wav"
    with _lock:
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            _write_wav(out, BUILTINS[name](), gain_db=6.0 if name == "boom" else 0.0)  # sub bass reads quiet
    return out


def _write_wav(path: Path, x: Any, gain_db: float = 0.0) -> None:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    # Level by the loudest 250 ms (so a short ding and a long buzzer sound equally loud), then
    # keep peaks under -1 dBFS.
    mono = x.mean(axis=1)
    win = int(0.25 * SR)
    power = np.convolve(mono ** 2, np.ones(win) / win, "valid") if len(mono) > win else [np.mean(mono ** 2)]
    rms = math.sqrt(float(np.max(power))) or 1.0
    x = x * (10 ** ((-13 + gain_db) / 20) / rms)
    peak = float(np.max(np.abs(x)))
    if peak > 0.89:
        x = x * (0.89 / peak)
    fade = min(len(x), int(0.01 * SR))
    x[-fade:] *= np.linspace(1, 0, fade)[:, None]
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((x * 32767).astype("<i2").tobytes())
    tmp.replace(path)


def _t(seconds: float) -> Any:
    import numpy as np

    return np.arange(int(seconds * SR)) / SR


def _env(t: Any, attack: float, decay: float) -> Any:
    import numpy as np

    return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / decay)


def _bell(f: float, seconds: float, decay: float, partials: tuple[tuple[float, float], ...]) -> Any:
    import numpy as np

    t = _t(seconds)
    x = sum(a * np.sin(2 * math.pi * f * r * t) * np.exp(-t / (decay / (1 + 0.6 * k)))
            for k, (r, a) in enumerate(partials))
    return x * np.minimum(1.0, t / 0.002)


def _additive(freq: Any, t: Any, harmonics: list[tuple[int, float]], limit: float = 9000) -> Any:
    """Band-limited additive tone with a time-varying frequency (array or float)."""
    import numpy as np

    f = np.broadcast_to(np.asarray(freq, dtype=np.float64), t.shape)
    phase = 2 * math.pi * np.cumsum(f) / SR
    out = np.zeros_like(t)
    for n, a in harmonics:
        mask = (f * n) < limit
        out += a * np.sin(n * phase) * mask
    return out


def _mix_at(parts: list[tuple[float, Any]], seconds: float) -> Any:
    import numpy as np

    out = np.zeros(int(seconds * SR))
    for at, x in parts:
        s = int(at * SR)
        e = min(len(out), s + len(x))
        out[s:e] += x[: e - s]
    return out


def _correct() -> Any:
    """Bright two-note 'correct answer' ding (C6 -> G6)."""
    partials = ((1.0, 1.0), (2.0, 0.35), (3.0, 0.15), (4.16, 0.08))
    return _mix_at([(0.0, _bell(1046.5, 0.5, 0.25, partials) * 0.8),
                    (0.11, _bell(1568.0, 0.9, 0.38, partials))], 1.0)


def _wrong() -> Any:
    """Harsh game-show 'wrong answer' buzzer."""
    import numpy as np

    t = _t(0.75)
    odd = [(n, 1.0 / n) for n in range(1, 60, 2)]  # square-ish
    x = _additive(98.0, t, odd) + _additive(103.5, t, odd) * 0.8 + _additive(196.0, t, [(n, 0.3 / n) for n in range(1, 30)])
    x = np.tanh(1.8 * x / np.max(np.abs(x)))
    env = np.minimum(1.0, t / 0.008) * np.minimum(1.0, (0.75 - t) / 0.05)
    return x * env


def _boom() -> Any:
    """Deep cinematic boom: a pitch-dropping sub hit, saturated so phones can hear it."""
    import numpy as np

    t = _t(1.6)
    f = 42 + 110 * np.exp(-t / 0.06)
    x = _additive(f, t, [(1, 1.0), (2, 0.25), (3, 0.08)])
    x = np.tanh(2.5 * x) * np.exp(-t / 0.55) * np.minimum(1.0, t / 0.003)
    rng = np.random.default_rng(7)
    click = rng.standard_normal(len(t)) * np.exp(-t / 0.008) * 0.25
    return x + click


def _cash() -> Any:
    """Cash-register 'cha-ching': a metallic rattle, then a bright inharmonic bell."""
    import numpy as np

    rng = np.random.default_rng(11)
    tn = _t(0.09)
    noise = rng.standard_normal(len(tn))
    # crude band-pass: difference of two moving averages
    k1, k2 = np.ones(3) / 3, np.ones(12) / 12
    rattle = (np.convolve(noise, k1, "same") - np.convolve(noise, k2, "same")) * np.exp(-tn / 0.025)
    ching = _bell(2637.0, 0.9, 0.3, ((1.0, 1.0), (2.76, 0.5), (5.4, 0.25), (8.9, 0.1)))
    return _mix_at([(0.0, rattle * 0.9), (0.05, rattle * 0.6), (0.13, ching)], 1.05)


def _airhorn() -> Any:
    """Three-blast air horn (two detuned sawtooth chords with a little pitch scoop)."""
    import numpy as np

    saw = [(n, 1.0 / n) for n in range(1, 40)]

    def blast(seconds: float) -> Any:
        t = _t(seconds)
        scoop = 1 - 0.06 * np.exp(-t / 0.03)
        vib = 1 + 0.004 * np.sin(2 * math.pi * 6 * t)
        x = sum(_additive(f * scoop * vib, t, saw) for f in (466.2, 587.3, 698.5))
        x = np.tanh(1.5 * x / np.max(np.abs(x)))
        return x * np.minimum(1.0, t / 0.01) * np.minimum(1.0, (seconds - t) / 0.03)

    return _mix_at([(0.0, blast(0.16)), (0.22, blast(0.16)), (0.44, blast(0.65))], 1.12)


BUILTINS = {"correct": _correct, "wrong": _wrong, "boom": _boom, "cash": _cash, "airhorn": _airhorn}


# --------------------------------------------------------------------------- ffmpeg

def flash_graph(hits: list[SfxHit], sc: SfxConfig, width: int, height: int, fps: int,
                src: str, out: str) -> list[str]:
    """A full-frame tint in each sound's color: snaps in, holds, fades out. Overlaid on `src`."""
    if not sc.flash:
        return []
    parts: list[str] = []
    last = src
    d = sc.flash_seconds
    fade_in, hold = min(0.05, d / 4), min(0.15, d / 3)
    k = 0
    for h in hits:
        if not h.color:
            continue
        c = h.color.lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", c):
            log.warning("Ignoring sfx color %r (use '#RRGGBB')", h.color)
            continue
        parts.append(
            f"color=c=0x{c}:s={width}x{height}:r={fps}:d={d:.3f},format=rgba,"
            f"colorchannelmixer=aa={sc.flash_opacity:.3f},"
            f"fade=t=in:st=0:d={fade_in:.3f}:alpha=1,fade=t=out:st={fade_in + hold:.3f}:d={d - fade_in - hold:.3f}:alpha=1,"
            f"setpts=PTS-STARTPTS+{h.t:.3f}/TB[fl{k}]"
        )
        nxt = f"flo{k}"
        parts.append(f"[{last}][fl{k}]overlay=x=0:y=0:eof_action=pass:format=auto[{nxt}]")
        last = nxt
        k += 1
    if not parts:
        return []
    parts.append(f"[{last}]null[{out}]")
    return parts


def sfx_graph(hits: list[SfxHit], first_input: int, volume: float, out: str) -> str | None:
    """Delay each sound to its time and mix them into one stream labelled `out`."""
    if not hits:
        return None
    parts = []
    for k, h in enumerate(hits):
        ms = int(round(h.t * 1000))
        parts.append(f"[{first_input + k}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                     f"volume={volume * h.volume:.3f},adelay={ms}:all=1[sx{k}]")
    labels = "".join(f"[sx{k}]" for k in range(len(hits)))
    if len(hits) == 1:
        parts.append(f"[sx0]anull[{out}]")
    else:
        parts.append(f"{labels}amix=inputs={len(hits)}:duration=longest:normalize=0[{out}]")
    return ";".join(parts)
