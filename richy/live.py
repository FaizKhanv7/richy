"""Live mode: `clipper live <twitch_or_youtube_url>`.

Records a stream into a rolling buffer, watches chat velocity and audio loudness, and whenever
one of them spikes, cuts the moment out of the buffer, transcribes only that piece and renders it
to data/clips/live/.

Threads (the expensive work never blocks the cheap real-time work):

    recorder   streamlink | ffmpeg  ->  30 s .ts segments (stream copy: almost no CPU)
                                    ->  8 kHz mono PCM on stdout -> loudness per second
    chat       Twitch IRC (anonymous) / YouTube (pytchat) / replayed .chat.json
    main loop  every second: new segments, chat rate, spike detection, cooldown, triggers,
               buffer pruning, signals.jsonl, status line
    worker     one clip at a time: transcribe the ~35 s snippet (model loaded once), render it.
               If triggers come faster than clips render, the queue is capped (live.max_queue)
               and further triggers are dropped and logged instead of falling behind forever.

Session folder data/live/<session_id>/:
    segments/      rolling buffer (last live.buffer_minutes), r001_00000.ts ... + run CSVs
    triggers/<n>/  source.ts (the snippet, kept so the dashboard can Regenerate), transcript.json
    chat.jsonl     every chat message with its session time
    signals.jsonl  chat rate + loudness every second (for tuning thresholds)
    triggers.jsonl every spike: values that caused it and what happened (clip/cooldown/dropped)
    session.json   what was recorded, when, with which settings

Times: everything is in "session seconds" since the session started. Segment and audio times come
from ffmpeg's media clock plus the session time at which each recorder run started; chat times
come from the wall clock. With --speed (replaying a local file) the session clock runs faster
so all three stay aligned.
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import random
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np

from .config import LiveChatConfig, LiveEnergyConfig, Settings
from .utils import (
    RichyError,
    detach_children,
    kill_children,
    read_json,
    require_binary,
    safe_id,
    spawn,
    write_json_atomic,
    _forget,
)

log = logging.getLogger("richy.live")

PCM_RATE = 8000  # loudness monitor sample rate
WHISPER_RATE = 16000


class LiveError(RichyError):
    pass


# --------------------------------------------------------------------------- target & clock

@dataclass
class Target:
    kind: str  # twitch | youtube | file | other
    url: str
    label: str
    channel: str | None = None
    chat_file: Path | None = None


def parse_target(url: str) -> Target:
    p = Path(url)
    if p.exists() and p.is_file():
        chat = p.with_name(p.stem + ".chat.json")
        return Target("file", str(p.resolve()), p.stem, chat_file=chat if chat.exists() else None)

    u = urlparse(url if "://" in url else "https://" + url)
    host = (u.hostname or "").lower()
    parts = [x for x in u.path.split("/") if x]
    if host.endswith("twitch.tv"):
        if not parts or parts[0] in ("videos", "directory", "settings"):
            raise LiveError("That isn't a Twitch channel URL. For past broadcasts use `clipper run <vod_url>`.")
        channel = parts[0].lower()
        if not re.fullmatch(r"[a-z0-9_]{2,25}", channel):
            raise LiveError(f"'{channel}' doesn't look like a Twitch channel name.")
        return Target("twitch", f"https://www.twitch.tv/{channel}", channel, channel=channel)
    if host.endswith("youtube.com") or host == "youtu.be":
        label = parts[0].lstrip("@") if parts and parts[0].startswith("@") else "youtube"
        return Target("youtube", u.geturl(), label)
    return Target("other", u.geturl(), host.split(".")[-2] if "." in host else "stream")


class Clock:
    """Session time in seconds. `speed` > 1 when replaying a file faster than real time."""

    def __init__(self, speed: float = 1.0) -> None:
        self.speed = speed
        self.t0 = time.monotonic()
        self.wall0 = time.time()

    def now(self) -> float:
        return (time.monotonic() - self.t0) * self.speed

    def from_wall(self, wall: float) -> float:
        return (wall - self.wall0) * self.speed


def _jsonl(path: Path, record: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(record, ensure_ascii=False)
    with lock, open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# --------------------------------------------------------------------------- signals

class EnergyMonitor:
    """Per-second loudness; a spike is a 2 s average well above the rolling baseline."""

    def __init__(self, cfg: LiveEnergyConfig) -> None:
        self.cfg = cfg
        self.hist: deque[tuple[float, float]] = deque()
        self.prev_spike = False
        self.latest: dict[str, Any] = {}
        self.lock = threading.Lock()

    def add(self, t: float, db: float) -> dict[str, Any] | None:
        """Add one second of audio. Returns the stats on the rising edge of a spike."""
        c = self.cfg
        with self.lock:
            self.hist.append((t, db))
            while self.hist and self.hist[0][0] < t - c.baseline_seconds - 2:
                self.hist.popleft()
            base = np.array([d for (ts, d) in self.hist if ts < t - 1.5])
            recent = [d for (ts, d) in self.hist if ts >= t - 1.5]
            cur = float(np.mean(recent))
            stats: dict[str, Any] = {"t": round(t, 1), "db": round(db, 1), "db_2s": round(cur, 1)}
            spike = False
            if len(base) >= 10:
                mean, std = float(base.mean()), max(float(base.std()), 1.5)
                z = (cur - mean) / std
                stats.update(base_db=round(mean, 1), z=round(z, 2), jump_db=round(cur - mean, 1))
                spike = (c.enabled and z >= c.spike_z and cur - mean >= c.min_jump_db
                         and cur >= c.min_level_db)
            stats["spike"] = spike
            rising = spike and not self.prev_spike
            self.prev_spike = spike
            self.latest = stats
            return dict(stats) if rising else None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.latest)


class ChatMonitor:
    """Messages per second over a short window vs. the rate over a longer baseline window."""

    def __init__(self, cfg: LiveChatConfig) -> None:
        self.cfg = cfg
        self.times: deque[float] = deque()
        self.lock = threading.Lock()
        self.first: float | None = None  # session time chat started flowing
        self.total = 0
        self.prev_spike = False
        self.latest: dict[str, Any] = {}

    def add(self, t: float) -> None:
        with self.lock:
            if self.first is None:
                self.first = t
            self.times.append(t)
            self.total += 1

    def mark_connected(self, t: float) -> None:
        with self.lock:
            if self.first is None:
                self.first = t

    def update(self, now: float) -> dict[str, Any] | None:
        """Recompute stats at `now`. Returns the stats on the rising edge of a spike."""
        c = self.cfg
        with self.lock:
            horizon = now - c.window_seconds - c.baseline_seconds
            while self.times and self.times[0] < horizon:
                self.times.popleft()
            recent = sum(1 for t in self.times if t >= now - c.window_seconds)
            older = len(self.times) - recent
            rate = recent / c.window_seconds
            span = 0.0 if self.first is None else min(c.baseline_seconds, now - c.window_seconds - self.first)
            base = older / span if span > 0 else 0.0
            ratio = rate / max(base, 0.05)
            ready = span >= min(c.baseline_seconds, 60.0)
            spike = c.enabled and ready and rate >= c.min_rate and ratio >= c.spike_ratio
            stats = {"t": round(now, 1), "rate": round(rate, 2), "base_rate": round(base, 2),
                     "ratio": round(ratio, 2), "spike": spike}
            rising = spike and not self.prev_spike
            self.prev_spike = spike
            self.latest = stats
            return dict(stats) if rising else None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.latest)


# --------------------------------------------------------------------------- buffer

@dataclass
class Segment:
    path: Path
    run: int
    start: float  # session seconds
    end: float


class Buffer:
    """Completed segments on disk; prunes everything older than keep_seconds that no pending
    clip still needs."""

    def __init__(self, keep_seconds: float) -> None:
        self.keep = keep_seconds
        self.segments: list[Segment] = []
        self.protected: dict[int, tuple[float, float]] = {}  # job n -> window still needed
        self.lock = threading.Lock()

    def add(self, seg: Segment) -> None:
        with self.lock:
            self.segments.append(seg)

    def covered_until(self) -> float:
        with self.lock:
            return self.segments[-1].end if self.segments else 0.0

    def window(self, start: float, end: float, peak: float) -> list[Segment]:
        """Segments overlapping [start, end] from the recorder run that contains the peak
        (segments from different runs can't be joined: their timestamps aren't continuous)."""
        with self.lock:
            hits = [s for s in self.segments if s.end > start and s.start < end]
        if not hits:
            return []
        at_peak = [s for s in hits if s.start <= peak <= s.end] or [min(hits, key=lambda s: abs(s.start - peak))]
        run = at_peak[0].run
        return [s for s in hits if s.run == run]

    def prune(self) -> int:
        with self.lock:
            if not self.segments:
                return 0
            cutoff = self.segments[-1].end - self.keep
            keep, drop = [], []
            for s in self.segments:
                needed = any(s.end > a and s.start < b for a, b in self.protected.values())
                (drop if s.end < cutoff and not needed else keep).append(s)
            self.segments = keep
        for s in drop:
            s.path.unlink(missing_ok=True)
        return len(drop)

    def stats(self) -> tuple[int, float]:
        with self.lock:
            return len(self.segments), sum(s.end - s.start for s in self.segments)


# --------------------------------------------------------------------------- recorder

class Recorder(threading.Thread):
    """streamlink | ffmpeg -> segments + PCM. Restarts with exponential backoff when the
    stream ends, goes offline or the connection drops."""

    def __init__(self, session: "LiveSession") -> None:
        super().__init__(name="recorder", daemon=True)
        self.s = session
        self.run_idx = 0
        self.procs: list[subprocess.Popen] = []
        self.current: tuple[int, Path] | None = None  # (run, csv path) being written
        self.run_offset: dict[int, float] = {}  # run -> session time of its media time 0
        self.last_data = 0.0  # session time of the last audio received
        self.online = False
        self.ff_stdin: Any = None

    # ---- main loop
    def run(self) -> None:
        lc = self.s.cfg.live
        delay = lc.retry_initial_seconds
        while not self.s.stop.is_set():
            self.run_idx += 1
            try:
                media = self._run_once(self.run_idx)
            except Exception as e:  # never let the recorder thread die silently
                log.exception("Recorder error: %s", e)
                media = 0.0
            self.online = False
            if self.s.stop.is_set():
                break
            if self.s.target.kind == "file":
                log.info("Reached the end of the file.")
                self.s.request_stop("end of input file")
                break
            if media > 60:
                delay = lc.retry_initial_seconds  # it was working; start the backoff over
            offline_for = self.s.clock.now() - max(self.last_data, 0.0) if self.last_data else self.s.clock.now()
            limit = lc.end_after_offline_minutes * 60
            if limit and offline_for >= limit:
                self.s.request_stop(f"stream offline for {offline_for / 60:.0f} min")
                break
            log.warning("Stream not available (%s). Retrying in %.0fs.",
                        self.s.last_recorder_error or "ended", delay)
            self.s.stop.wait(delay)
            delay = min(delay * 2, lc.retry_max_seconds)

    def stop_processes(self) -> None:
        """Ask the current run to finish: ffmpeg flushes the last segment on EOF / 'q'."""
        for p in self.procs:
            if p.poll() is None and p.args and "streamlink" in " ".join(map(str, p.args)):
                p.terminate()
        if self.ff_stdin is not None:
            try:
                self.ff_stdin.write(b"q")
                self.ff_stdin.flush()
            except OSError:
                pass

    # ---- one connection
    def _commands(self, run: int) -> tuple[list[str] | None, list[str], Path]:
        lc = self.s.cfg.live
        seg_dir = self.s.dir / "segments"
        csv = seg_dir / f"r{run:03d}.csv"
        ffmpeg = require_binary("ffmpeg")
        if self.s.target.kind == "file":
            src = None
            inp = ["-readrate", f"{self.s.clock.speed:g}", "-i", self.s.target.url]
        else:
            src = [sys.executable, "-m", "streamlink", "--stdout", "--loglevel", "warning",
                   "--retry-open", "2"]
            if self.s.target.kind == "twitch" and lc.twitch_disable_ads:
                src.append("--twitch-disable-ads")
            src += [*lc.streamlink_args, self.s.target.url, lc.quality]
            inp = ["-i", "pipe:0"]
        ff = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *inp,
              # output 1: stream-copied segments (no re-encoding)
              "-map", "0:v:0?", "-map", "0:a:0", "-c", "copy",
              "-f", "segment", "-segment_time", str(lc.segment_seconds), "-segment_format", "mpegts",
              "-segment_list", str(csv), "-segment_list_type", "csv", "-segment_list_flags", "+live",
              str(seg_dir / f"r{run:03d}_%05d.ts"),
              # output 2: low-rate mono PCM for the loudness monitor
              "-map", "0:a:0", "-ac", "1", "-ar", str(PCM_RATE), "-f", "s16le", "pipe:1"]
        return src, ff, csv

    def _run_once(self, run: int) -> float:
        src_cmd, ff_cmd, csv = self._commands(run)
        csv.parent.mkdir(parents=True, exist_ok=True)
        self.procs = []
        err_tail: deque[str] = deque(maxlen=20)

        def pump_stderr(stream: Any, name: str) -> None:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    err_tail.append(f"{name}: {line}")
                    log.debug("%s: %s", name, line)

        if src_cmd:
            log.info("Connecting to %s (%s)...", self.s.target.url, self.s.cfg.live.quality)
            sl = spawn(src_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            ff = spawn(ff_cmd, stdin=sl.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert sl.stdout is not None
            sl.stdout.close()  # ffmpeg owns the read end now
            self.procs = [sl, ff]
            self.ff_stdin = None
        else:
            ff = spawn(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.procs = [ff]
            self.ff_stdin = ff.stdin
        for p, name in zip(self.procs, ["streamlink", "ffmpeg"] if src_cmd else ["ffmpeg"]):
            threading.Thread(target=pump_stderr, args=(p.stderr, name), daemon=True).start()

        # Read PCM: one second at a time -> loudness. Also marks the run's media-time origin.
        assert ff.stdout is not None
        per_sec = PCM_RATE * 2
        buf = b""
        seconds = 0
        try:
            while True:
                chunk = ff.stdout.read(per_sec)
                if not chunk:
                    break
                if run not in self.run_offset:
                    self.run_offset[run] = self.s.clock.now() - len(chunk) / per_sec
                    self.current = (run, csv)
                    self.online = True
                    log.info("Recording (run %d). Segments: %s", run, csv.parent)
                buf += chunk
                while len(buf) >= per_sec:
                    a = np.frombuffer(buf[:per_sec], dtype="<i2").astype(np.float32) / 32768.0
                    buf = buf[per_sec:]
                    db = max(20 * math.log10(max(float(np.sqrt((a * a).mean())), 1e-6)), -90.0)
                    t = self.run_offset[run] + seconds
                    seconds += 1
                    self.last_data = self.s.clock.now()
                    self.s.on_audio_second(t, db)
        finally:
            for p in self.procs:
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
                _forget(p)
            self.ff_stdin = None
        if seconds == 0:
            # streamlink knows *why* (offline, geo-blocked, ...); ffmpeg only sees an empty pipe.
            lines = list(err_tail)
            sl = [x for x in lines if x.startswith("streamlink")]
            msg = (next((x for x in reversed(sl) if "error" in x.lower()), None)
                   or next((x for x in reversed(lines) if "error" in x.lower()), None)
                   or (lines[-1] if lines else None))
            if msg and ("no playable streams" in msg.lower() or "offline" in msg.lower()):
                msg = "offline"
            self.s.last_recorder_error = msg
        else:
            self.s.last_recorder_error = None
        return float(seconds)


def read_new_segments(csv: Path, seen: int, run: int, offset: float, seg_dir: Path) -> tuple[list[Segment], int]:
    """Parse lines of ffmpeg's live segment list that we haven't seen yet."""
    try:
        lines = csv.read_text(encoding="utf-8").splitlines()
    except OSError:
        return [], seen
    out = []
    for line in lines[seen:]:
        parts = line.rsplit(",", 2)
        if len(parts) != 3:
            break  # partially written line; pick it up next time
        try:
            name, a, b = parts[0], float(parts[1]), float(parts[2])
        except ValueError:
            break
        out.append(Segment(seg_dir / name, run, offset + a, offset + b))
        seen += 1
    return out, seen


# --------------------------------------------------------------------------- chat

class ChatThread(threading.Thread):
    def __init__(self, session: "LiveSession", name: str) -> None:
        super().__init__(name=name, daemon=True)
        self.s = session
        self.connected = False

    def backoff_loop(self, connect_once: Callable[[], None]) -> None:
        lc = self.s.cfg.live
        delay = lc.retry_initial_seconds
        while not self.s.stop.is_set():
            started = time.monotonic()
            try:
                connect_once()
            except Exception as e:
                log.warning("%s: %s", self.name, e)
            self.connected = False
            if self.s.stop.is_set():
                break
            if time.monotonic() - started > 120:
                delay = lc.retry_initial_seconds
            log.info("%s: reconnecting in %.0fs", self.name, delay)
            self.s.stop.wait(delay)
            delay = min(delay * 2, lc.retry_max_seconds)


class TwitchChat(ChatThread):
    """Anonymous, read-only Twitch IRC (justinfan login; needs no account or token)."""

    def __init__(self, session: "LiveSession", channel: str) -> None:
        super().__init__(session, "twitch-chat")
        self.channel = channel

    def run(self) -> None:
        self.backoff_loop(self._connect_once)

    def _connect_once(self) -> None:
        raw = socket.create_connection(("irc.chat.twitch.tv", 6697), timeout=15)
        sock = ssl.create_default_context().wrap_socket(raw, server_hostname="irc.chat.twitch.tv")
        try:
            nick = f"justinfan{random.randint(10000, 99999)}"
            sock.sendall(f"NICK {nick}\r\nJOIN #{self.channel}\r\n".encode())
            sock.settimeout(1.0)
            buf = b""
            last = time.monotonic()
            while not self.s.stop.is_set():
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    if time.monotonic() - last > 360:  # Twitch pings every ~5 min
                        raise ConnectionError("no data for 6 minutes")
                    continue
                if not data:
                    raise ConnectionError("connection closed by Twitch")
                last = time.monotonic()
                buf += data
                *lines, buf = buf.split(b"\r\n")
                for line in lines:
                    self._on_line(sock, line.decode("utf-8", errors="replace"))
        finally:
            sock.close()

    def _on_line(self, sock: ssl.SSLSocket, line: str) -> None:
        if line.startswith("PING"):
            sock.sendall(("PONG" + line[4:] + "\r\n").encode())
        elif " PRIVMSG " in line:
            prefix, _, rest = line.partition(" PRIVMSG ")
            _, _, msg = rest.partition(" :")
            self.s.on_chat(prefix.lstrip(":").split("!")[0], msg, self.s.clock.now())
        elif " JOIN " in line and not self.connected:
            self.connected = True
            self.s.chat.mark_connected(self.s.clock.now())
            log.info("Chat: connected to #%s (anonymous, read-only)", self.channel)
        elif " RECONNECT" in line:
            raise ConnectionError("Twitch asked us to reconnect")


class YouTubeChat(ChatThread):
    """YouTube live chat via pytchat. The live video id is resolved with yt-dlp, so channel
    /live URLs work and a new broadcast is picked up after a restart."""

    def __init__(self, session: "LiveSession") -> None:
        super().__init__(session, "youtube-chat")

    def run(self) -> None:
        self.backoff_loop(self._connect_once)

    def _video_id(self) -> str:
        import yt_dlp

        quiet = logging.getLogger("richy.live.ytdlp")
        quiet.setLevel(logging.CRITICAL)  # failures are raised and reported once by the retry loop
        opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True, "logger": quiet}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(self.s.target.url, download=False, process=False)
        while info and info.get("_type") == "url":
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(info["url"], download=False, process=False)
        if not info or not info.get("id"):
            raise ConnectionError("could not resolve the live video id")
        if info.get("live_status") not in (None, "is_live"):
            raise ConnectionError(f"video is {info.get('live_status')}, not live")
        return info["id"]

    def _connect_once(self) -> None:
        import pytchat

        vid = self._video_id()
        chat = pytchat.create(video_id=vid, interruptable=False)
        log.info("Chat: connected to YouTube live chat for %s", vid)
        self.connected = True
        self.s.chat.mark_connected(self.s.clock.now())
        try:
            while not self.s.stop.is_set() and chat.is_alive():
                items = chat.get().items
                for c in items:
                    t = self.s.clock.from_wall(c.timestamp / 1000) if c.timestamp else self.s.clock.now()
                    self.s.on_chat(c.author.name, c.message, t)
                if not items:
                    self.s.stop.wait(1.0)
            if not self.s.stop.is_set():
                chat.raise_for_status()
                raise ConnectionError("chat ended")
        finally:
            chat.terminate()


class ReplayChat(ChatThread):
    """Replays <file>.chat.json alongside a local file (timestamps = seconds into the file)."""

    def __init__(self, session: "LiveSession", path: Path) -> None:
        super().__init__(session, "chat-replay")
        data = read_json(path)
        if isinstance(data, dict):
            data = data.get("messages") or data.get("comments") or []
        msgs = []
        for m in data:
            try:
                msgs.append((float(m["timestamp"] if isinstance(m, dict) else m[0]),
                             str(m.get("message", "") if isinstance(m, dict) else m[1])))
            except (KeyError, TypeError, ValueError, IndexError):
                continue
        self.msgs = sorted(msgs)
        self.path = path

    def run(self) -> None:
        log.info("Chat: replaying %d messages from %s", len(self.msgs), self.path.name)
        self.s.chat.mark_connected(0.0)
        for ts, msg in self.msgs:
            while not self.s.stop.is_set() and self.s.clock.now() < ts:
                self.s.stop.wait(min(0.25, (ts - self.s.clock.now()) / self.s.clock.speed))
            if self.s.stop.is_set():
                return
            self.s.on_chat("replay", msg, ts)


# --------------------------------------------------------------------------- jobs & worker

@dataclass
class Job:
    n: int
    peak: float
    start: float
    end: float
    kinds: list[str]
    stats: dict[str, Any]
    created: float
    state: str = "waiting"  # waiting -> queued -> processing -> done | failed
    source: Path | None = None
    moment: dict[str, Any] = field(default_factory=dict)


def _score(kinds: list[str], stats: dict[str, Any], cfg: Settings) -> float:
    """0-10 strength for sorting in the dashboard: 5 = just over the threshold."""
    lc = cfg.live
    parts = []
    e, c = stats.get("energy") or {}, stats.get("chat") or {}
    if "audio" in kinds and e.get("z") is not None:
        parts.append(e["z"] / lc.energy.spike_z)
    if "chat" in kinds and c.get("ratio") is not None:
        parts.append(c["ratio"] / lc.chat.spike_ratio)
    base = 5 * max(parts) if parts else 5.0
    return round(min(10.0, base + (1.5 if len(parts) > 1 else 0.0)), 1)


def _reason(kinds: list[str], stats: dict[str, Any]) -> str:
    out = []
    c, e = stats.get("chat") or {}, stats.get("energy") or {}
    if "chat" in kinds and c:
        out.append(f"chat {c.get('rate', 0):.1f} msg/s ({c.get('ratio', 0):.1f}x usual {c.get('base_rate', 0):.1f})")
    if "audio" in kinds and e:
        out.append(f"audio spike +{e.get('jump_db', 0):.1f} dB (z {e.get('z', 0):.1f})")
    return "; ".join(out) or "spike"


class Worker(threading.Thread):
    """Transcribes and renders one clip at a time. The whisper model is loaded once."""

    def __init__(self, session: "LiveSession") -> None:
        super().__init__(name="clip-worker", daemon=True)
        self.s = session
        self.q: queue.Queue[Job | None] = queue.Queue()
        self.model: Any = None
        self.language = session.cfg.transcribe.language
        self.busy: Job | None = None
        self.done = 0
        self.failed = 0

    def run(self) -> None:
        if self.s.cfg.render.subtitles.enabled and not self.s.dry_run:
            try:
                from .transcribe import _load_model

                tc = self.s.cfg.transcribe  # live clips are captions: use the caption model
                self.model = _load_model(tc.model_copy(update={"model": tc.clip_model or tc.model}))
                log.info("Whisper model ready.")
            except RichyError as e:
                log.error("%s. Live clips will have no subtitles.", e)
        while True:
            job = self.q.get()
            if job is None:
                return
            self.busy = job
            try:
                self._process(job)
                self.done += 1
            except Exception as e:  # one bad clip must not stop the session
                self.failed += 1
                job.state = "failed"
                log.error("Clip #%d failed: %s", job.n, e)
                log.debug("traceback", exc_info=True)
            finally:
                self.busy = None

    def _transcribe(self, job: Job, out: Path) -> Path:
        m = job.moment
        words: list[dict[str, Any]] = []
        if self.model is not None:
            ffmpeg = require_binary("ffmpeg")
            a, b = max(0.0, m["start"] - 0.5), m["end"] + 0.5
            proc = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}",
                 "-i", str(job.source), "-vn", "-ac", "1", "-ar", str(WHISPER_RATE), "-f", "s16le", "-"],
                capture_output=True, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
            )
            audio = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
            if audio.size:
                segments, info = self.model.transcribe(
                    audio, language=self.language, beam_size=self.s.cfg.live.beam_size,
                    word_timestamps=True, vad_filter=True,
                    condition_on_previous_text=False,
                )
                for seg in segments:
                    for w in seg.words or []:
                        if w.word.strip():
                            words.append({"word": w.word.strip(), "start": round(a + w.start, 3),
                                          "end": round(a + w.end, 3), "probability": round(w.probability, 3)})
                if self.language is None and words and info.language_probability > 0.6:
                    self.language = info.language
                    log.info("Detected language '%s'; using it for the rest of the session.", info.language)
        path = out / "transcript.json"
        write_json_atomic(path, {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "language": self.language, "words": words})
        return path

    def _process(self, job: Job) -> None:
        from .config import load_config
        from .render import render

        job.state = "processing"
        out = job.source.parent  # type: ignore[union-attr]
        t0 = time.monotonic()
        tpath = self._transcribe(job, out)
        t1 = time.monotonic()
        cfg = load_config(self.s.cfg.source) if self.s.cfg.source else self.s.cfg  # pick up render tweaks
        res = render(self.s.session_id, cfg, force=True, workers=1, moments=[job.moment],
                     video=job.source, transcript_path=tpath, out_dir=self.s.cfg.paths.live_clips_dir)
        t2 = time.monotonic()
        if not res or res[0].status == "failed":
            raise LiveError(res[0].error if res else "render produced nothing")
        job.state = "done"
        lag = (self.s.clock.now() - job.peak) / self.s.clock.speed  # real seconds, even when replaying fast
        log.info("[bold green]Clip #%d ready[/] %s  (%.0fs after the moment; transcribe %.1fs, render %.1fs)",
                 job.n, res[0].path, lag, t1 - t0, t2 - t1, extra={"markup": True})
        _jsonl(self.s.dir / "clips.jsonl", {"n": job.n, "path": str(res[0].path), "peak": job.peak,
                                           "kinds": job.kinds, "lag_seconds": round(lag, 1),
                                           "transcribe_seconds": round(t1 - t0, 1),
                                           "render_seconds": round(t2 - t1, 1)}, self.s.file_lock)


# --------------------------------------------------------------------------- session

class LiveSession:
    def __init__(self, target: Target, cfg: Settings, speed: float = 1.0, dry_run: bool = False,
                 use_chat: bool = True) -> None:
        self.target = target
        self.cfg = cfg
        self.dry_run = dry_run
        self.clock = Clock(speed)
        self.session_id = safe_id(f"{target.label}_{datetime.now():%Y%m%d_%H%M%S}")
        self.dir = cfg.paths.live_dir / self.session_id
        self.stop = threading.Event()
        self.stop_reason: str | None = None
        self.file_lock = threading.Lock()
        self.last_recorder_error: str | None = None

        self.energy = EnergyMonitor(cfg.live.energy)
        self.chat = ChatMonitor(cfg.live.chat)
        self.buffer = Buffer(cfg.live.buffer_minutes * 60)
        self.energy_events: queue.Queue[dict[str, Any]] = queue.Queue()
        self.jobs: list[Job] = []
        self.next_n = 1
        self.last_clip_peak: float | None = None
        self.csv_seen: dict[int, int] = {}
        self.chat_messages = 0

        self.recorder = Recorder(self)
        self.worker = Worker(self)
        self.chat_thread: ChatThread | None = None
        if use_chat and cfg.live.chat.enabled:
            if target.kind == "twitch" and target.channel:
                self.chat_thread = TwitchChat(self, target.channel)
            elif target.kind == "youtube":
                self.chat_thread = YouTubeChat(self)
            elif target.kind == "file" and target.chat_file:
                self.chat_thread = ReplayChat(self, target.chat_file)
        if self.chat_thread is None:
            log.info("No chat for this source; triggering on audio only.")

    # ---- callbacks from threads
    def on_audio_second(self, t: float, db: float) -> None:
        rising = self.energy.add(t, db)
        if rising:
            self.energy_events.put(rising)

    def on_chat(self, user: str, message: str, t: float) -> None:
        self.chat.add(t)
        self.chat_messages += 1
        _jsonl(self.dir / "chat.jsonl", {"t": round(t, 2), "user": user, "message": message}, self.file_lock)

    def request_stop(self, reason: str) -> None:
        if not self.stop.is_set():
            self.stop_reason = reason
            log.info("Stopping: %s", reason)
            self.stop.set()

    # ---- main loop
    def run(self) -> None:
        self.cfg.paths.ensure()
        (self.dir / "segments").mkdir(parents=True, exist_ok=True)
        (self.dir / "triggers").mkdir(exist_ok=True)
        self._write_session(status="recording")
        detach_children(True)
        log.info("Live session [bold]%s[/] -> %s", self.session_id, self.dir, extra={"markup": True})
        if self.dry_run:
            log.info("Dry run: triggers are logged, no clips are made.")

        self.worker.start()
        self.recorder.start()
        if self.chat_thread:
            self.chat_thread.start()

        last_status = self.clock.now()
        # The dashboard asks a background session to stop by creating this file (console
        # signals don't reach a process that has no console window).
        stop_file = Path(os.environ["RICHY_STOP_FILE"]) if os.environ.get("RICHY_STOP_FILE") else None
        try:
            while not self.stop.is_set():
                self.stop.wait(1.0 / max(1.0, self.clock.speed))
                if stop_file is not None and stop_file.exists():
                    self.request_stop("stop requested from the dashboard")
                    break
                self._tick()
                if self.clock.now() - last_status >= self.cfg.live.status_interval_seconds * self.clock.speed:
                    self._status()
                    last_status = self.clock.now()
        except KeyboardInterrupt:
            self.request_stop("Ctrl+C")
        self._shutdown()

    def _tick(self) -> None:
        now = self.clock.now()
        self._poll_segments()

        chat_edge = self.chat.update(now) if self.chat_thread else None
        energy_snap, chat_snap = self.energy.snapshot(), self.chat.snapshot() if self.chat_thread else None
        if energy_snap or chat_snap:
            _jsonl(self.dir / "signals.jsonl", {"t": round(now, 1), "audio": energy_snap, "chat": chat_snap},
                   self.file_lock)

        if chat_edge:
            self._trigger("chat", chat_edge["t"] - self.cfg.live.chat.delay_seconds, chat_edge, energy_snap)
        while not self.energy_events.empty():
            ev = self.energy_events.get_nowait()
            self._trigger("audio", ev["t"], chat_snap, ev)

        self._advance_jobs(now, final=False)
        self.buffer.prune()

    def _poll_segments(self) -> None:
        for run, offset in list(self.recorder.run_offset.items()):
            csv = self.dir / "segments" / f"r{run:03d}.csv"
            new, self.csv_seen[run] = read_new_segments(csv, self.csv_seen.get(run, 0), run, offset,
                                                         self.dir / "segments")
            for seg in new:
                self.buffer.add(seg)

    # ---- triggers
    def _trigger(self, kind: str, peak: float, chat: dict[str, Any] | None, energy: dict[str, Any] | None) -> None:
        lc = self.cfg.live
        now = self.clock.now()
        stats = {"chat": chat, "energy": energy}
        record: dict[str, Any] = {"wall": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "t": round(now, 1), "signal": kind, "peak": round(peak, 1), **stats}

        recent = next((j for j in reversed(self.jobs) if abs(j.peak - peak) <= lc.pre_seconds), None)
        if now < lc.warmup_seconds:
            record["action"] = "ignored_warmup"
        elif recent is not None and kind not in recent.kinds and recent.state == "waiting":
            recent.kinds.append(kind)  # second signal confirming the same moment
            recent.stats.update({k: v for k, v in stats.items() if v})
            record["action"] = f"merged_into_clip_{recent.n}"
        elif self.last_clip_peak is not None and peak - self.last_clip_peak < lc.cooldown_seconds:
            record["action"] = "cooldown"
            record["cooldown_left"] = round(lc.cooldown_seconds - (peak - self.last_clip_peak), 1)
        elif sum(j.state in ("waiting", "queued") for j in self.jobs) >= lc.max_queue:
            record["action"] = "dropped_queue_full"
        else:
            job = Job(self.next_n, peak, peak - lc.pre_seconds, peak + lc.post_seconds, [kind], stats, now)
            self.next_n += 1
            self.jobs.append(job)
            self.last_clip_peak = peak
            self.buffer.protected[job.n] = (job.start - 1, job.end + 1)
            record["action"] = "dry_run" if self.dry_run else f"clip_{job.n}"

        _jsonl(self.dir / "triggers.jsonl", record, self.file_lock)
        c, e = chat or {}, energy or {}
        log.info("Trigger [%s] at %s -> %s | chat %.1f/s (%.1fx base %.1f) | audio %.1f dB (%+.1f dB, z %.1f)",
                kind, _hms(peak), record["action"], c.get("rate", 0), c.get("ratio", 0), c.get("base_rate", 0),
                e.get("db_2s", e.get("db", 0)) or 0, e.get("jump_db", 0) or 0, e.get("z", 0) or 0)

    def _advance_jobs(self, now: float, final: bool) -> None:
        covered = self.buffer.covered_until()
        recording = self.recorder.online
        for job in self.jobs:
            if job.state != "waiting":
                continue
            ready = covered >= job.end
            stale = (not recording and now - job.created > 30) or now - job.end > self.cfg.live.segment_seconds * 3 + 60
            if not (ready or stale or final):
                continue
            if self.dry_run:
                job.state = "done"
                self.buffer.protected.pop(job.n, None)
                continue
            try:
                self._extract(job)
                job.state = "queued"
                self.worker.q.put(job)
                log.info("Clip #%d queued (%s-%s, %s); %d ahead of it.", job.n, _hms(job.start), _hms(job.end),
                         "+".join(job.kinds), sum(j.state in ("queued", "processing") for j in self.jobs) - 1)
            except LiveError as e:
                job.state = "failed"
                log.warning("Clip #%d skipped: %s", job.n, e)
            finally:
                self.buffer.protected.pop(job.n, None)

    def _extract(self, job: Job) -> None:
        """Copy the segments around the moment into triggers/<n>/source.ts. MPEG-TS segments
        from the same ffmpeg run can be joined byte for byte, so this is instant."""
        segs = self.buffer.window(job.start, job.end, job.peak)
        if not segs:
            raise LiveError("no buffered video around that moment (recorder was offline?)")
        out = self.dir / "triggers" / f"{job.n:03d}"
        out.mkdir(parents=True, exist_ok=True)
        src = out / "source.ts"
        with open(src, "wb") as dst:
            for s in segs:
                with open(s.path, "rb") as f:
                    shutil.copyfileobj(f, dst)
        base = segs[0].start
        start = max(job.start, segs[0].start) - base
        end = min(job.end, segs[-1].end) - base
        if end - start < 5:
            raise LiveError(f"only {end - start:.1f}s of video available around that moment")
        job.source = src
        job.moment = {
            "rank": job.n, "start": round(start, 3), "end": round(end, 3),
            "peak": round(min(max(job.peak - base, start), end), 3),
            "score": _score(job.kinds, job.stats, self.cfg),
            "category": "+".join(job.kinds),
            "reason": _reason(job.kinds, job.stats),
            "session_time": [round(job.start, 1), round(job.end, 1)],
        }
        write_json_atomic(out / "trigger.json", {"n": job.n, "peak": job.peak, "kinds": job.kinds,
                                                 "stats": job.stats, "moment": job.moment,
                                                 "segments": [s.path.name for s in segs]})

    # ---- status & shutdown
    def _status(self) -> None:
        n, secs = self.buffer.stats()
        c, e = self.chat.snapshot(), self.energy.snapshot()
        q = sum(j.state in ("waiting", "queued") for j in self.jobs)
        state = "recording" if self.recorder.online else f"offline ({self.last_recorder_error or 'waiting'})"
        chat = (f"chat {c.get('rate', 0):.1f}/s (base {c.get('base_rate', 0):.1f}, {self.chat_messages} msgs)"
                if self.chat_thread else "no chat")
        audio = f"audio {e.get('db', 0):.0f} dB (base {e.get('base_db', 0):.0f})" if e else "audio -"
        log.info("%s %s | buffer %d segs / %.1f min | %s | %s | clips %d done, %d queued%s",
                 _hms(self.clock.now()), state, n, secs / 60, chat, audio, self.worker.done, q,
                 f", 1 rendering (#{self.worker.busy.n})" if self.worker.busy else "")

    def _shutdown(self) -> None:
        self.stop.set()
        try:
            self.recorder.stop_processes()
            self.recorder.join(timeout=25)
            self._poll_segments()
            self._advance_jobs(self.clock.now(), final=True)
            pending = sum(j.state in ("queued", "processing") for j in self.jobs)
            if pending:
                log.info("Finishing %d clip(s) still in the queue... (Ctrl+C again to abort)", pending)
            self.worker.q.put(None)
            while self.worker.is_alive():
                self.worker.join(timeout=0.5)
        except KeyboardInterrupt:
            log.warning("Aborted; unfinished clips were dropped.")
            kill_children()
        finally:
            self._write_session(status="stopped")
            detach_children(False)
        log.info("Session %s ended (%s): %d clip(s) made, %d failed. Triggers: %s",
                 self.session_id, self.stop_reason or "stopped", self.worker.done, self.worker.failed,
                 self.dir / "triggers.jsonl")

    def _write_session(self, status: str) -> None:
        write_json_atomic(self.dir / "session.json", {
            "session_id": self.session_id, "status": status, "url": self.target.url, "kind": self.target.kind,
            "started_at": datetime.fromtimestamp(self.clock.wall0, timezone.utc).isoformat(timespec="seconds"),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "speed": self.clock.speed, "dry_run": self.dry_run, "stop_reason": self.stop_reason,
            "clips_done": self.worker.done, "clips_failed": self.worker.failed,
            "live_config": self.cfg.live.model_dump(mode="json"),
        })


def _hms(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


def run_live(url: str, cfg: Settings, speed: float = 1.0, dry_run: bool = False, use_chat: bool = True) -> LiveSession:
    require_binary("ffmpeg")
    target = parse_target(url)
    if target.kind != "file" and speed != 1.0:
        raise LiveError("--speed only works when replaying a local file.")
    if target.kind == "other":
        log.warning("Not a Twitch/YouTube URL; trying streamlink anyway (no chat).")
    session = LiveSession(target, cfg, speed=speed, dry_run=dry_run, use_chat=use_chat)
    if hasattr(signal, "SIGBREAK"):
        # The dashboard's Stop button sends Ctrl+Break; treat it exactly like Ctrl+C.
        def _on_break(_sig: int, _frame: Any) -> None:
            raise KeyboardInterrupt
        signal.signal(signal.SIGBREAK, _on_break)
    session.run()
    return session
