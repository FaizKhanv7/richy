"""Stage 1: get source video into data/raw/.

VODs (YouTube, Twitch, anything yt-dlp supports):
    data/raw/<video_id>.mp4    best video <= max_height + best audio, merged by ffmpeg
    data/raw/<video_id>.json   title, channel, duration, url, + technical details

Live recording (streamlink) is not implemented yet.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yt_dlp
from yt_dlp.utils import DownloadError, ExtractorError, parse_bytes

from .config import Settings
from .utils import (
    RichyError,
    ffprobe,
    make_progress,
    read_json,
    require_binary,
    safe_id,
    write_json_atomic,
)

log = logging.getLogger("richy.ingest")


class IngestError(RichyError):
    pass


@dataclass
class IngestResult:
    video_id: str
    video_path: Path
    meta_path: Path
    skipped: bool = False


# --------------------------------------------------------------------------- errors

_COOKIE_HINT = "If you have access with your own account, set ingest.cookies_from_browser (e.g. 'firefox') in config.yaml."

# (substrings to look for in yt-dlp's lowercased error text, friendly explanation)
_ERROR_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("private video", "this video is private"), "This video is private."),
    (("members-only", "join this channel", "subscriber-only", "subscribers only", "only available to subscribers"),
     "This VOD is restricted to channel members/subscribers. " + _COOKIE_HINT),
    (("sign in to confirm your age", "age-restricted", "inappropriate for some users"),
     "This video is age-restricted. " + _COOKIE_HINT),
    (("not a bot",),
     "YouTube is asking for a bot check. Update yt-dlp (pip install -U yt-dlp) and/or use cookies. " + _COOKIE_HINT),
    (("not made this video available in your country", "geo restrict", "not available in your country"),
     "This video is geo-blocked in your region."),
    (("premieres in", "live event will begin", "this live event"),
     "This video hasn't started yet (scheduled premiere/live event)."),
    (("video unavailable", "video is unavailable", "has been removed", "no longer available", "does not exist",
      "account associated with this video has been terminated", "copyright claim", "vod is gone"),
     "The video is unavailable: it was removed/deleted, or the URL is wrong."),
    (("http error 404",), "Not found (HTTP 404): the VOD was probably deleted or has expired."),
    (("http error 429", "too many requests"), "Rate-limited by the site (HTTP 429). Wait a while and retry."),
    (("unsupported url",), "This URL isn't supported. Pass a direct YouTube or Twitch VOD URL."),
    (("unable to download webpage", "getaddrinfo failed", "timed out", "connection reset"),
     "Network error while contacting the site. Check your connection and retry."),
]

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _clean(msg: str) -> str:
    return _ANSI_RE.sub("", msg).replace("ERROR: ", "").strip()


def _explain(err: Exception, url: str) -> IngestError:
    text = _clean(str(err))
    low = text.lower()
    for needles, hint in _ERROR_HINTS:
        if any(n in low for n in needles):
            return IngestError(f"{hint}\n  url:    {url}\n  yt-dlp: {text}")
    return IngestError(f"Download failed for {url}\n  yt-dlp: {text}")


class _YdlLogger:
    """Route yt-dlp output into our logger instead of letting it print to stdout."""

    def debug(self, msg: str) -> None:
        log.debug(_clean(msg))

    def info(self, msg: str) -> None:
        log.debug(_clean(msg))

    def warning(self, msg: str) -> None:
        log.warning("yt-dlp: %s", _clean(msg))

    def error(self, msg: str) -> None:
        # Errors are re-raised as exceptions and explained by _explain(); avoid printing twice.
        log.debug("yt-dlp error: %s", _clean(msg))


# --------------------------------------------------------------------------- progress

class _DownloadProgress:
    """yt-dlp progress/postprocessor hooks -> rich progress bars (one per downloaded stream)."""

    def __init__(self, progress: Any) -> None:
        self.progress = progress
        self.task: Any = None
        self.current: str | None = None

    def hook(self, d: dict[str, Any]) -> None:
        fn = d.get("filename") or d.get("tmpfilename")
        if fn != self.current:
            self.current = fn
            fmt = d.get("info_dict") or {}
            if fmt.get("vcodec") in (None, "none"):
                kind = "audio"
            elif fmt.get("acodec") in (None, "none"):
                kind = f"video {fmt.get('height') or '?'}p"
            else:
                kind = f"video+audio {fmt.get('height') or '?'}p"
            self.task = self.progress.add_task(f"Downloading {kind}", total=None)

        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            self.progress.update(self.task, completed=d.get("downloaded_bytes") or 0, total=total)
        elif d.get("status") == "finished":
            done = d.get("total_bytes") or d.get("downloaded_bytes") or 1
            self.progress.update(self.task, completed=done, total=done)

    def pp_hook(self, d: dict[str, Any]) -> None:
        if d.get("status") == "started":
            name = d.get("postprocessor", "postprocess")
            label = {"Merger": "Merging video+audio (ffmpeg)", "VideoRemuxer": "Remuxing to mp4 (ffmpeg)",
                     "FixupM3u8": "Fixing HLS container (ffmpeg)"}.get(name, f"ffmpeg: {name}")
            log.info(label)


# --------------------------------------------------------------------------- yt-dlp options

def _ydl_opts(cfg: Settings, progress: _DownloadProgress | None) -> dict[str, Any]:
    ic = cfg.ingest
    h = ic.max_height
    sort = [f"res:{h}"]
    if ic.prefer_h264:
        sort += ["vcodec:h264", "acodec:m4a"]

    opts: dict[str, Any] = {
        # best video <= h + best audio; else a single file <= h; else anything at all
        "format": f"bv*[height<={h}]+ba/b[height<={h}]/bv*+ba/b",
        "format_sort": sort,
        "merge_output_format": "mp4",
        "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}],
        "outtmpl": {"default": str(cfg.paths.raw_dir / "%(id)s.%(ext)s")},
        "restrictfilenames": True,
        "windowsfilenames": True,
        "noplaylist": True,
        "retries": ic.retries,
        "fragment_retries": ic.fragment_retries,
        "concurrent_fragment_downloads": ic.concurrent_fragments,
        "continuedl": True,  # resume .part files after an interruption
        "noprogress": True,
        "quiet": True,
        "logger": _YdlLogger(),
        "ffmpeg_location": require_binary("ffmpeg"),
    }
    if progress is not None:
        opts["progress_hooks"] = [progress.hook]
        opts["postprocessor_hooks"] = [progress.pp_hook]
    if ic.rate_limit:
        opts["ratelimit"] = parse_bytes(ic.rate_limit)
    if ic.cookies_from_browser:
        opts["cookiesfrombrowser"] = (ic.cookies_from_browser,)
    if ic.cookies_file:
        opts["cookiefile"] = str(ic.cookies_file)
    return opts


def _downloaded_file(info: dict[str, Any], raw_dir: Path) -> Path | None:
    candidates: list[str] = []
    for d in info.get("requested_downloads") or []:
        if d.get("filepath"):
            candidates.append(d["filepath"])
    if info.get("filepath"):
        candidates.append(info["filepath"])
    for c in candidates:
        p = Path(c)
        if p.suffix.lower() == ".mp4" and p.exists():
            return p
    # Last resort: look for <id>.mp4 written by our outtmpl.
    p = raw_dir / f"{info.get('id')}.mp4"
    return p if p.exists() else None


# --------------------------------------------------------------------------- public API

def ingest(url: str, cfg: Settings, force: bool = False) -> IngestResult:
    """Download a VOD to data/raw/<video_id>.mp4 and write metadata JSON next to it."""
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        raise IngestError(f"Expected an http(s) URL, got: {url!r}")
    require_binary("ffprobe")
    cfg.paths.ensure()
    raw_dir = cfg.paths.raw_dir

    with make_progress() as bar:
        progress = _DownloadProgress(bar)
        with yt_dlp.YoutubeDL(_ydl_opts(cfg, progress)) as ydl:
            log.info("Fetching info for %s", url)
            try:
                info = ydl.extract_info(url, download=False)
            except (DownloadError, ExtractorError) as e:
                raise _explain(e, url) from None
            if not info:
                raise IngestError(f"yt-dlp returned no info for {url}")
            if info.get("_type") in ("playlist", "multi_video") or "entries" in info:
                raise IngestError("That URL is a playlist/channel. Pass the URL of a single VOD.")

            live_status = info.get("live_status")
            if info.get("is_live") or live_status in ("is_live", "is_upcoming"):
                raise IngestError(
                    "That URL is a live (or upcoming) stream, not a VOD. "
                    "Live recording isn't implemented yet; use the VOD once the stream has ended."
                )
            if live_status == "post_live":
                log.warning("Stream ended recently; the VOD may still be processing and could be incomplete.")

            video_id = safe_id(info["id"])
            video_path = raw_dir / f"{video_id}.mp4"
            meta_path = raw_dir / f"{video_id}.json"
            log.info("%s - %s (%s)", video_id, info.get("title"), info.get("channel") or info.get("uploader"))

            if video_path.exists() and meta_path.exists() and not force:
                log.info("Already downloaded: %s (use --force to re-download)", video_path)
                skipped = True
            else:
                skipped = False
            if not skipped:
                if force:
                    video_path.unlink(missing_ok=True)
                    meta_path.unlink(missing_ok=True)
                try:
                    result = ydl.process_ie_result(info, download=True)
                except (DownloadError, ExtractorError) as e:
                    raise _explain(e, url) from None

    if skipped:  # outside the progress display: chat download shows its own
        _maybe_chat(video_id, read_json(meta_path), cfg, force=False)
        return IngestResult(video_id, video_path, meta_path, skipped=True)

    downloaded = _downloaded_file(result or info, raw_dir)
    if downloaded is None:
        raise IngestError(f"yt-dlp finished but no .mp4 was found in {raw_dir}")
    if downloaded.resolve() != video_path.resolve():
        os.replace(downloaded, video_path)

    meta = _build_metadata(video_id, url, result or info, video_path)
    write_json_atomic(meta_path, meta)
    log.info("Saved %s (%.0f s, %sx%s)", video_path, meta["duration"] or 0, meta.get("width"), meta.get("height"))
    _maybe_chat(video_id, meta, cfg, force=force)
    return IngestResult(video_id, video_path, meta_path)


def _maybe_chat(video_id: str, meta: dict[str, Any], cfg: Settings, force: bool) -> None:
    """Chat replay is the best highlight signal for ended streams (see chat.py)."""
    if not cfg.ingest.chat:
        return
    from .chat import fetch_chat

    fetch_chat(video_id, meta, cfg, force=force)


def _build_metadata(video_id: str, url: str, info: dict[str, Any], video_path: Path) -> dict[str, Any]:
    probe = ffprobe(video_path)
    streams = probe.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    if not a:
        log.warning("Downloaded file has no audio stream; transcription will fail.")

    try:
        duration = float(probe.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = info.get("duration")

    fps = None
    if v.get("avg_frame_rate") and "/" in v["avg_frame_rate"]:
        n, d = v["avg_frame_rate"].split("/")
        fps = round(int(n) / int(d), 3) if int(d) else None

    return {
        "video_id": video_id,
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader") or info.get("uploader_id"),
        "channel_url": info.get("channel_url") or info.get("uploader_url"),
        "duration": duration,
        "url": info.get("webpage_url") or url,
        "source_url": url,
        "platform": info.get("extractor_key"),
        "upload_date": info.get("upload_date"),
        "width": v.get("width"),
        "height": v.get("height"),
        "fps": fps,
        "vcodec": v.get("codec_name"),
        "acodec": a.get("codec_name"),
        "file": video_path.name,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def record_live(url: str, cfg: Settings) -> IngestResult:
    """Record a live stream with streamlink. Not implemented yet."""
    raise NotImplementedError("Live recording is not implemented yet.")
