"""Emoji pop-ups: pick moments from the clip's words, and build the animated pop as PNG frames.

Images come from assets/emoji/<name>.png if you drop one in (any size, transparent background),
otherwise they're drawn from the color emoji font (Segoe UI Emoji on Windows). Each animation is
rendered once into assets/emoji/.cache/ and reused, so the render cost is just an overlay.

The animation is a fixed-size frame sequence (pop-in with overshoot + slight tilt, gentle bob,
shrink/fade out) instead of an ffmpeg per-frame scale: overlaying a constant-size input is cheaper
and avoids ffmpeg's trouble with frames that change size mid-stream.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import EmojiConfig, EmojiTrigger

log = logging.getLogger("richy.emoji")

ANIM_VERSION = 1
_lock = threading.Lock()  # parallel render workers may want the same animation at once
_warned: set[str] = set()


@dataclass
class Pop:
    t: float  # clip-relative start time
    name: str
    trigger: EmojiTrigger
    word: str


def _norm(text: str) -> str:
    return re.sub(r"[^\w']+", "", text.lower()).replace("'", "")


# Emoji used to fill in when trigger words alone give too few pop-ups, by the clip's category.
_CATEGORY_FILL = {
    "funny": ["laugh", "skull", "laugh", "eyes"],
    "hype": ["fire", "win", "fire", "shock"],
    "shocking": ["shock", "eyes", "skull", "shock"],
    "wholesome": ["love", "clap", "love", "hundred"],
}
_DEFAULT_FILL = ["fire", "laugh", "shock", "hundred", "eyes"]
_FALLBACK_EMOJI = {"laugh": "😂", "skull": "💀", "eyes": "👀", "fire": "🔥", "win": "🏆", "shock": "😱",
                   "love": "❤️", "clap": "👏", "hundred": "💯", "think": "🤔"}


def _trigger(ec: EmojiConfig, name: str) -> EmojiTrigger:
    return ec.triggers.get(name) or EmojiTrigger(emoji=_FALLBACK_EMOJI.get(name, "🔥"), words=[])


def pick_pops(words: list[dict[str, Any]], ec: EmojiConfig, duration: float,
              category: str | None = None) -> list[Pop]:
    """1) Trigger words: walk the clip's words in order; the longest matching phrase at each word
    wins. 2) If that gives fewer than min_per_clip, fill in on emphatic words (ending in ! or ?,
    ALL CAPS, or right after a pause) with emoji that fit the clip's category. Always subject to
    max_per_clip and min_gap_seconds."""
    if not ec.enabled or ec.max_per_clip == 0 or not words:
        return []
    phrases = sorted(
        ((tuple(_norm(p) for p in phrase.split()), name, trig)
         for name, trig in ec.triggers.items() for phrase in trig.words),
        key=lambda x: -len(x[0]),
    )
    tokens = [_norm(w["word"]) for w in words]
    pops: list[Pop] = []
    last = -1e9
    recent: list[str] = []
    for i, w in enumerate(words):
        t = float(w["start"])
        if t < 0.3 or t > duration - 0.5 or t - last < ec.min_gap_seconds:
            continue
        for phrase, name, trig in phrases:
            if phrase and tuple(tokens[i:i + len(phrase)]) == phrase:
                if name in recent[-1:]:  # same emoji twice in a row looks repetitive; keep looking
                    continue
                pops.append(Pop(max(0.0, t - 0.05), name, trig, w["word"]))
                recent.append(name)
                last = t
                break
        if len(pops) >= ec.max_per_clip:
            break

    want = min(ec.min_per_clip, ec.max_per_clip)
    if len(pops) < want:
        cands: list[tuple[float, float, int, str]] = []  # (priority, time, word index, emoji name)
        for i, w in enumerate(words):
            t = float(w["start"])
            if t < 0.3 or t > duration - 0.8:
                continue
            raw = w["word"].strip()
            letters = re.sub(r"[^A-Za-z]", "", raw)
            gap = t - float(words[i - 1]["end"]) if i else 1.0
            prio, name = 0.0, None
            if raw.endswith("!"):
                prio, name = 3.0, None
            elif raw.endswith("?"):
                prio, name = 2.5, "think"
            elif len(letters) >= 3 and letters.isupper():
                prio = 2.0
            elif gap >= 0.6 and len(letters) >= 3:
                prio = 1.0
            elif len(letters) >= 7:
                prio = 0.5
            if prio > 0:
                cands.append((prio, t, i, name or ""))
        fill = _CATEGORY_FILL.get(category or "", _DEFAULT_FILL)
        k = 0
        for prio, t, i, name in sorted(cands, key=lambda c: (-c[0], c[1])):
            if len(pops) >= want:
                break
            if any(abs(t - p.t) < ec.min_gap_seconds for p in pops):
                continue
            if not name:
                name = fill[k % len(fill)]
                k += 1
            pops.append(Pop(max(0.0, t - 0.05), name, _trigger(ec, name), words[i]["word"]))
        pops.sort(key=lambda p: p.t)
    return pops


# --------------------------------------------------------------------------- images

def _base_image(name: str, trig: EmojiTrigger, ec: EmojiConfig, emoji_dir: Path) -> Any | None:
    """Full-resolution RGBA emoji, tightly cropped. None if it can't be drawn."""
    from PIL import Image, ImageDraw, ImageFont

    custom = emoji_dir / f"{name}.png"
    if custom.exists():
        img = Image.open(custom).convert("RGBA")
    else:
        try:
            font = ImageFont.truetype(ec.font, 109)  # Segoe UI Emoji's native color size
        except OSError:
            if ec.font not in _warned:
                _warned.add(ec.font)
                log.warning("Emoji font %s not found; add PNGs to %s or set render.emoji.font.", ec.font, emoji_dir)
            return None
        text = trig.emoji.replace("️", "")  # variation selector: no shaping engine to consume it
        img = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((40, 40), text, font=font, embedded_color=True)
    bbox = img.getbbox()
    if not bbox:
        log.warning("Emoji '%s' rendered empty; the font may not contain it.", name)
        return None
    img = img.crop(bbox)
    side = max(img.size)  # center on a square canvas so scaling keeps the aspect
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return square


def _ease_out_back(p: float) -> float:
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (p - 1) ** 3 + c1 * (p - 1) ** 2


def canvas_size(ec: EmojiConfig) -> int:
    return int(ec.size * 1.5) // 2 * 2  # room for overshoot, tilt and bob


def pop_frames(pop: Pop, ec: EmojiConfig, emoji_dir: Path, fps: int) -> Path | None:
    """Directory with 000.png ... NNN.png for this emoji's pop animation (cached)."""
    from PIL import Image

    custom = emoji_dir / f"{pop.name}.png"
    src_id = hashlib.sha1(custom.read_bytes()).hexdigest()[:10] if custom.exists() else f"{pop.trigger.emoji}|{ec.font}"
    key = hashlib.sha1(f"{ANIM_VERSION}|{src_id}|{ec.size}|{ec.duration_seconds}|{fps}".encode()).hexdigest()[:12]
    out = emoji_dir / ".cache" / f"{pop.name}_{key}"
    with _lock:
        if (out / "done").exists():
            return out
        base = _base_image(pop.name, pop.trigger, ec, emoji_dir)
        if base is None:
            return None
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)

        C = canvas_size(ec)
        n = max(2, round(ec.duration_seconds * fps))
        n_in, n_out = max(1, round(0.25 * fps)), max(1, round(0.18 * fps))
        for f in range(n):
            t = f / fps
            if f < n_in:  # pop in: overshoot ~1.1x, untilt, fade in quickly
                p = (f + 1) / n_in
                scale, angle, alpha = max(0.05, _ease_out_back(p)), -14 * (1 - p), min(1.0, p * 2)
            elif f >= n - n_out:  # out: shrink and fade
                p = (f - (n - n_out) + 1) / n_out
                scale, angle, alpha = 1 - 0.45 * p, 0.0, 1 - p
            else:  # hold: gentle bob
                scale, angle, alpha = 1 + 0.035 * math.sin(2 * math.pi * 1.6 * t), 4 * math.sin(2 * math.pi * 0.8 * t), 1.0
            side = max(2, int(ec.size * scale))
            img = base.resize((side, side), Image.LANCZOS)
            if angle:
                img = img.rotate(angle, resample=Image.BICUBIC, expand=True)
            if alpha < 1:
                a = img.getchannel("A").point(lambda v: int(v * alpha))
                img.putalpha(a)
            frame = Image.new("RGBA", (C, C), (0, 0, 0, 0))
            bob = int(-6 * math.sin(2 * math.pi * 1.6 * t)) if n_in <= f < n - n_out else 0
            frame.paste(img, ((C - img.width) // 2, (C - img.height) // 2 + bob), img)
            frame.save(tmp / f"{f:03d}.png")
        (tmp / "done").write_text("ok")
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
    return out
