"""Manual clips: you pick the exact start/end, richy downloads (just that part, if needed),
captions and renders it like any other clip.

    clipper clip "<url>" 1:23:45 1:24:20
    clipper clip VIDEO_ID 5025 5060          # a video that's already in data/raw/

If the full video is already in data/raw/ it's used directly. Otherwise only the requested range
(plus a little padding) is downloaded to data/raw/sections/, so clipping 30 s out of a 6-hour
stream takes seconds instead of a full download. The clip lands in data/clips/ as
<video_id>_<n>.mp4 with n >= 900, so it never collides with detected clips, and shows up in the
dashboard like the rest (Trim, Regenerate and Download all work).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from .config import Settings
from .render import ClipResult, render
from .utils import RichyError, require_binary, safe_id

log = logging.getLogger("richy.manual")

FIRST_RANK = 900
PAD = 3.0  # seconds downloaded on each side of a section, so cuts are clean


class ManualClipError(RichyError):
    pass


def parse_time(text: str) -> float:
    """'1:23:45', '83:45', '5025', '5025.5', '1h23m45s' -> seconds."""
    s = str(text).strip().lower()
    m = re.fullmatch(r"(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?", s)
    if m and any(m.groups()) and not re.fullmatch(r"[\d.]+", s):
        h, mi, se = m.groups()
        return int(h or 0) * 3600 + int(mi or 0) * 60 + float(se or 0)
    parts = s.split(":")
    if not 1 <= len(parts) <= 3:
        raise ManualClipError(f"Can't read the time {text!r}. Use 1:23:45, 83:45 or seconds.")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ManualClipError(f"Can't read the time {text!r}. Use 1:23:45, 83:45 or seconds.") from None
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total


def fmt_time(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _next_rank(cfg: Settings, video_id: str) -> int:
    used = set()
    p = cfg.paths
    for d in (p.clips_dir, p.live_clips_dir, p.approved_dir, p.rejected_dir):
        for f in d.glob(f"{video_id}_*.mp4"):
            tail = f.stem[len(video_id) + 1:]
            if tail.isdigit():
                used.add(int(tail))
    n = FIRST_RANK
    while n in used:
        n += 1
    return n


def _download_section(url: str, cfg: Settings, start: float, end: float) -> tuple[str, Path, float, dict[str, Any]]:
    """Download [start - PAD, end + PAD] of a VOD. Returns (video_id, path, section_start, info)."""
    import yt_dlp
    from yt_dlp.utils import DownloadError, ExtractorError, download_range_func

    from .ingest import _explain, _ydl_opts

    opts = _ydl_opts(cfg, None)
    with yt_dlp.YoutubeDL(opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except (DownloadError, ExtractorError) as e:
            raise _explain(e, url) from None
    if not info:
        raise ManualClipError(f"yt-dlp returned no info for {url}")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise ManualClipError("That's a live stream; clip it with `clipper live`, or wait for the VOD.")
    video_id = safe_id(info["id"])
    duration = float(info.get("duration") or 0)
    if duration and start >= duration:
        raise ManualClipError(f"Start {fmt_time(start)} is past the end of the video ({fmt_time(duration)}).")

    full = cfg.paths.raw_dir / f"{video_id}.mp4"
    if full.exists():
        return video_id, full, 0.0, info

    a = max(0.0, start - PAD)
    b = min(duration, end + PAD) if duration else end + PAD
    sections = cfg.paths.raw_dir / "sections"
    sections.mkdir(parents=True, exist_ok=True)
    out = sections / f"{video_id}_{int(a)}-{int(b)}.mp4"
    if not out.exists():
        log.info("Downloading %s-%s of %s (only that part)...", fmt_time(a), fmt_time(b), video_id)
        opts = _ydl_opts(cfg, None)
        opts["outtmpl"] = {"default": str(out.with_suffix("")) + ".%(ext)s"}
        opts["download_ranges"] = download_range_func(None, [(a, b)])
        opts["force_keyframes_at_cuts"] = True  # exact cut, so our offsets line up
        opts["postprocessors"] = [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}]
        with yt_dlp.YoutubeDL(opts) as ydl:
            try:
                ydl.process_ie_result(info, download=True)
            except (DownloadError, ExtractorError) as e:
                raise _explain(e, url) from None
        if not out.exists():
            found = sorted(sections.glob(out.stem + ".*"))
            if not found:
                raise ManualClipError(f"yt-dlp finished but {out.name} wasn't written.")
            found[0].replace(out)
    return video_id, out, a, info


def make_clip(source: str, start: str | float, end: str | float, cfg: Settings,
              title: str | None = None) -> ClipResult:
    require_binary("ffmpeg")
    cfg.paths.ensure()
    t0 = parse_time(start) if isinstance(start, str) else float(start)
    t1 = parse_time(end) if isinstance(end, str) else float(end)
    if t1 <= t0:
        raise ManualClipError(f"End ({fmt_time(t1)}) must be after start ({fmt_time(t0)}).")
    if t1 - t0 < 1:
        raise ManualClipError("The clip must be at least 1 second long.")
    if t1 - t0 > 600:
        raise ManualClipError("Manual clips are limited to 10 minutes.")
    if t1 - t0 > 180:
        log.warning("That's a %.0f s clip; shorts are usually under a minute.", t1 - t0)

    source = source.strip()
    meta: dict[str, Any] = {}
    if re.match(r"^https?://", source, re.I):
        video_id, video, offset, info = _download_section(source, cfg, t0, t1)
        meta = {"title": info.get("title"), "url": info.get("webpage_url") or source}
    else:
        video_id = safe_id(source)
        video = cfg.paths.raw_dir / f"{video_id}.mp4"
        offset = 0.0
        if not video.exists():
            raise ManualClipError(f"No video at {video}. Pass the video's URL instead of its id.")

    rank = _next_rank(cfg, video_id)
    rel_start, rel_end = t0 - offset, t1 - offset
    moment = {
        "rank": rank,
        "start": round(rel_start, 3),
        "end": round(rel_end, 3),
        "peak": round(rel_start, 3),  # no punch zoom: you chose the framing
        "duration": round(t1 - t0, 3),
        "score": None,
        "category": "manual",
        "title": title,
        "reason": f"Manual clip {fmt_time(t0)}-{fmt_time(t1)}" + (f" of {meta['title']}" if meta.get("title") else ""),
        "source_start": t0,
        "source_end": t1,
        "manual": True,
    }
    log.info("Making clip %s_%d from %s to %s (%.1f s)", video_id, rank, fmt_time(t0), fmt_time(t1), t1 - t0)
    results = render(video_id, cfg, force=True, moments=[moment], video=video)
    if not results:
        raise ManualClipError("Render produced nothing.")
    res = results[0]
    if res.status == "failed":
        raise ManualClipError(res.error or "Render failed.")
    return res
