"""Chat replay for VODs -> data/raw/<id>.chat.json.

Live mode is good at finding clips because it watches chat; for an ended stream we get the same
signal from the chat replay:

    Twitch VODs     Twitch's public GraphQL comments API (the one the web player uses). The VOD
                    is split into time ranges fetched in parallel, so a few hours take ~a minute.
    YouTube         yt-dlp's `live_chat` subtitle track (only exists for streamed VODs/premieres).

Output format (also read by detect.py and by `clipper live` when replaying a file):
    [{"timestamp": <seconds from video start>, "user": "...", "message": "..."}, ...]
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import Settings
from .utils import RichyError, make_progress, write_json_atomic

log = logging.getLogger("richy.chat")

TWITCH_GQL = "https://gql.twitch.tv/gql"
TWITCH_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"  # public web-player client id
TWITCH_COMMENTS_HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"


class ChatError(RichyError):
    pass


def chat_path(cfg: Settings, video_id: str) -> Path:
    return cfg.paths.raw_dir / f"{video_id}.chat.json"


# --------------------------------------------------------------------------- Twitch

def _gql(body: Any, timeout: float = 20) -> Any:
    req = urllib.request.Request(
        TWITCH_GQL, data=json.dumps(body).encode(), method="POST",
        headers={"Client-ID": TWITCH_CLIENT_ID, "Content-Type": "application/json",
                 "User-Agent": "Mozilla/5.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise ChatError(f"Twitch API HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < 4:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise ChatError(f"Twitch API unreachable: {e}") from None
    raise ChatError("Twitch API failed")


def _comments_page(vod: str, offset: float | None = None, cursor: str | None = None) -> dict[str, Any]:
    variables: dict[str, Any] = {"videoID": vod}
    if cursor:
        variables["cursor"] = cursor
    else:
        variables["contentOffsetSeconds"] = int(offset or 0)
    data = _gql([{"operationName": "VideoCommentsByOffsetOrCursor", "variables": variables,
                  "extensions": {"persistedQuery": {"version": 1, "sha256Hash": TWITCH_COMMENTS_HASH}}}])
    item = data[0] if isinstance(data, list) else data
    if item.get("errors"):
        raise ChatError(f"Twitch API error: {item['errors'][0].get('message')}")
    video = (item.get("data") or {}).get("video")
    if not video:
        raise ChatError("Twitch returned no video (deleted, sub-only, or wrong id)")
    return video.get("comments") or {}


def _parse_edges(edges: list[dict[str, Any]]) -> list[tuple[str, float, str, str]]:
    out = []
    for e in edges:
        n = e.get("node") or {}
        try:
            t = float(n["contentOffsetSeconds"])
        except (KeyError, TypeError, ValueError):
            continue
        frags = ((n.get("message") or {}).get("fragments")) or []
        text = "".join(f.get("text") or "" for f in frags).strip()
        user = ((n.get("commenter") or {}).get("displayName")) or ""
        out.append((n.get("id") or f"{t}:{user}:{text}", t, user, text))
    return out


def _twitch_range(vod: str, start: float, end: float, on_progress: Any) -> list[tuple[str, float, str, str]]:
    """All comments with start <= t < end. Follows cursors (fast); if Twitch refuses the cursor
    (it sometimes demands an integrity token), falls back to stepping by offset."""
    out: list[tuple[str, float, str, str]] = []
    page = _comments_page(vod, offset=start)
    pos = start
    while True:
        items = _parse_edges(page.get("edges") or [])
        out += [c for c in items if start <= c[1] < end]
        last_t = max((c[1] for c in items), default=pos)
        if last_t > pos:
            on_progress(min(last_t, end) - pos)
            pos = last_t
        has_next = (page.get("pageInfo") or {}).get("hasNextPage")
        if not items or last_t >= end or not has_next:
            break
        cursor = (page.get("edges") or [{}])[-1].get("cursor")
        try:
            page = _comments_page(vod, cursor=cursor) if cursor else _comments_page(vod, offset=int(last_t) + 1)
        except ChatError:
            nxt = int(last_t) + (1 if int(last_t) == int(pos) else 0)
            page = _comments_page(vod, offset=max(nxt, int(pos) + 1))
    if pos < end:
        on_progress(end - pos)
    return out


def _twitch_chat(vod: str, duration: float, workers: int) -> list[dict[str, Any]]:
    n = max(1, min(workers, int(duration // 300) or 1))
    bounds = [duration * i / n for i in range(n + 1)]
    seen: dict[str, tuple[float, str, str]] = {}
    with make_progress() as progress:
        task = progress.add_task("Downloading Twitch chat", total=duration)

        def advance(dt: float) -> None:
            progress.advance(task, dt)

        with ThreadPoolExecutor(n) as pool:
            futures = [pool.submit(_twitch_range, vod, a, b, advance) for a, b in zip(bounds, bounds[1:])]
            for f in futures:
                for cid, t, user, text in f.result():
                    seen[cid] = (t, user, text)
    msgs = sorted(seen.values())
    return [{"timestamp": round(t, 2), "user": u, "message": m} for t, u, m in msgs]


# --------------------------------------------------------------------------- YouTube

def _youtube_chat(url: str, cfg: Settings) -> list[dict[str, Any]] | None:
    import yt_dlp

    with tempfile.TemporaryDirectory() as tmp:
        opts = {
            "skip_download": True, "writesubtitles": True, "subtitleslangs": ["live_chat"],
            "outtmpl": {"default": str(Path(tmp) / "chat.%(ext)s")}, "quiet": True, "noprogress": True,
            "noplaylist": True, "logger": _QuietLogger(),
        }
        if cfg.ingest.cookies_from_browser:
            opts["cookiesfrombrowser"] = (cfg.ingest.cookies_from_browser,)
        if cfg.ingest.cookies_file:
            opts["cookiefile"] = str(cfg.ingest.cookies_file)
        log.info("Downloading YouTube live chat replay (can take a minute for long streams)...")
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if "live_chat" not in (info.get("subtitles") or {}):
                return None
            ydl.process_ie_result(info, download=True)
        files = list(Path(tmp).glob("*.live_chat.json"))
        if not files:
            return None
        return _parse_youtube_live_chat(files[0])


def _parse_youtube_live_chat(path: Path) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            replay = obj.get("replayChatItemAction") or {}
            try:
                t = int(replay.get("videoOffsetTimeMsec")) / 1000
            except (TypeError, ValueError):
                continue
            for act in replay.get("actions") or []:
                item = (act.get("addChatItemAction") or {}).get("item") or {}
                r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                if not r:
                    continue
                parts = []
                for run in (r.get("message") or {}).get("runs") or []:
                    if "text" in run:
                        parts.append(run["text"])
                    elif "emoji" in run:
                        e = run["emoji"]
                        parts.append((e.get("shortcuts") or [e.get("emojiId", "")])[0])
                user = ((r.get("authorName") or {}).get("simpleText")) or ""
                out.append({"timestamp": round(max(0.0, t), 2), "user": user, "message": " ".join(parts).strip()})
    out.sort(key=lambda m: m["timestamp"])
    return out


class _QuietLogger:
    def debug(self, msg: str) -> None:
        log.debug(msg)

    info = debug

    def warning(self, msg: str) -> None:
        log.debug("yt-dlp: %s", msg)

    def error(self, msg: str) -> None:
        log.debug("yt-dlp error: %s", msg)


# --------------------------------------------------------------------------- public API

def fetch_chat(video_id: str, meta: dict[str, Any], cfg: Settings, force: bool = False) -> Path | None:
    """Download the chat replay for an ingested VOD. Returns the path, or None if there is none.
    Never raises for expected failures: chat is a bonus signal, not a requirement."""
    out = chat_path(cfg, video_id)
    if out.exists() and not force:
        return out
    platform = (meta.get("platform") or "").lower()
    url = meta.get("url") or meta.get("source_url") or ""
    duration = float(meta.get("duration") or 0)
    try:
        if "twitch" in platform or "twitch.tv" in url:
            m = re.search(r"(\d{5,})", video_id) or re.search(r"/videos/(\d+)", url)
            if not m:
                log.info("No Twitch VOD id in %s; skipping chat.", video_id)
                return None
            msgs = _twitch_chat(m.group(1), duration or 36000, cfg.ingest.chat_workers)
        elif "youtube" in platform or "youtu" in url:
            msgs = _youtube_chat(url, cfg)
            if msgs is None:
                log.info("No live chat replay for this YouTube video (only streams have one).")
                return None
        else:
            log.info("Chat download isn't supported for %s; detection uses audio + transcript.", platform or url)
            return None
    except Exception as e:  # network, API changes, yt-dlp quirks: warn and carry on without chat
        log.warning("Could not download chat (%s); detection will use audio + transcript only.", e)
        log.debug("chat traceback", exc_info=True)
        return None
    if not msgs:
        log.info("Chat replay is empty.")
        return None
    write_json_atomic(out, msgs)
    log.info("Saved %d chat messages to %s", len(msgs), out.name)
    return out
