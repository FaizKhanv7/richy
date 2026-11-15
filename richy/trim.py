"""Trim a rendered clip: keep only some time ranges of it (cut the head/tail, or cut sections
out of the middle). Used by the dashboard's Trim editor.

The untouched render is kept in data/originals/<name>.mp4, so a trim is always applied to the
original (re-trimming never loses footage) and can be undone. The ranges are stored in the
clip's sidecar .json as "trim": {"keep": [[a, b], ...], "original_duration": d}, so Regenerate
re-applies them to the fresh render.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .config import Settings
from .utils import RichyError, ffprobe, media_duration, replace_with_retry, run_ffmpeg_capture

log = logging.getLogger("richy.trim")

FADE = 0.02  # s; tiny audio fade at each cut so joins don't click
MIN_PIECE = 0.3


class TrimError(RichyError):
    pass


def originals_dir(cfg: Settings) -> Path:
    return cfg.paths.data_dir / "originals"


def original_path(cfg: Settings, name: str) -> Path:
    return originals_dir(cfg) / f"{name}.mp4"


def normalize(keep: list[list[float]], duration: float) -> list[list[float]]:
    """Clamp, sort and merge ranges; drop slivers."""
    out: list[list[float]] = []
    for a, b in sorted((max(0.0, float(a)), min(duration, float(b))) for a, b in keep):
        if b - a < MIN_PIECE:
            continue
        if out and a <= out[-1][1] + 0.05:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a, 3), round(b, 3)] for a, b in out]


def cut(src: Path, dst: Path, keep: list[list[float]], cfg: Settings) -> None:
    """Write `dst` containing only the `keep` ranges of `src`, joined in order (re-encoded, frame-accurate)."""
    has_audio = any(s.get("codec_type") == "audio" for s in ffprobe(src).get("streams", []))
    parts, labels = [], []
    for i, (a, b) in enumerate(keep):
        parts.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
        if has_audio:
            d = b - a
            fades = ""
            if i > 0:
                fades += f",afade=t=in:st=0:d={FADE}"
            if i < len(keep) - 1:
                fades += f",afade=t=out:st={max(0.0, d - FADE):.3f}:d={FADE}"
            parts.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS{fades}[a{i}]")
            labels.append(f"[a{i}]")
    n = len(keep)
    parts.append("".join(labels) + f"concat=n={n}:v=1:a={1 if has_audio else 0}[v]" + ("[a]" if has_audio else ""))
    rc = cfg.render
    tmp = dst.with_name(dst.stem + ".trim.tmp.mp4")
    args = ["-i", str(src), "-filter_complex", ";".join(parts), "-map", "[v]"]
    if has_audio:
        args += ["-map", "[a]", "-c:a", "aac", "-b:a", rc.audio_bitrate, "-ar", "48000"]
    args += ["-c:v", "libx264", "-preset", rc.preset, "-crf", str(rc.crf), "-profile:v", "high",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    try:
        run_ffmpeg_capture(args)
    except RichyError as e:
        tmp.unlink(missing_ok=True)
        raise TrimError(str(e)) from None
    replace_with_retry(tmp, dst)


def apply(clip: Path, name: str, keep: list[list[float]], cfg: Settings) -> list[list[float]]:
    """Trim `clip` in place to `keep` (times in the ORIGINAL clip). Backs up the original first."""
    orig = original_path(cfg, name)
    if not orig.exists():
        orig.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(clip, orig)
    duration = media_duration(orig) or 0.0
    keep = normalize(keep, duration)
    if not keep:
        raise TrimError("Nothing left to keep; the trim would remove the whole clip.")
    if len(keep) == 1 and keep[0][0] <= 0.05 and keep[0][1] >= duration - 0.05:
        restore(clip, name, cfg)  # keeping everything = no trim
        return []
    cut(orig, clip, keep, cfg)
    log.info("Trimmed %s: kept %s", name, ", ".join(f"{a:.1f}-{b:.1f}" for a, b in keep))
    return keep


def restore(clip: Path, name: str, cfg: Settings) -> bool:
    """Put the untrimmed original back. Returns False if there was no backup."""
    orig = original_path(cfg, name)
    if not orig.exists():
        return False
    replace_with_retry(orig, clip)
    return True


def forget(name: str, cfg: Settings) -> None:
    """Drop the backup (after a regenerate replaced the clip with a fresh render)."""
    original_path(cfg, name).unlink(missing_ok=True)
