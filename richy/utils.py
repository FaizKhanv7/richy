"""Shared helpers: logging, errors, JSON I/O, ffmpeg/ffprobe wrappers."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

# On Windows, piped/redirected stdout defaults to the ANSI code page (cp1252), which can't
# encode rich's spinner glyphs (or many video titles). Force UTF-8 so output never crashes.
for _stream in (sys.stdout, sys.stderr):
    if _stream and hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

console = Console()
log = logging.getLogger("richy")


class RichyError(Exception):
    """An expected, user-facing failure. The CLI prints the message without a traceback."""


def get_env(name: str) -> str | None:
    """An environment variable such as an API key. On Windows, `setx` only reaches programs
    started *after* it ran, so a terminal/VS Code/dashboard that was already open doesn't see a
    newly saved key. If it's missing from this process, read the saved value from the user's
    environment in the registry (and cache it in os.environ for child processes)."""
    value = os.environ.get(name)
    if value or os.name != "nt":
        return value or None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            raw, kind = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    value = os.path.expandvars(raw) if kind == winreg.REG_EXPAND_SZ else str(raw)
    value = value.strip().strip('"')
    if value:
        os.environ[name] = value
        log.debug("Read %s from the saved user environment (this terminal predates `setx`).", name)
    return value or None


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
        force=True,
    )
    # Third-party libraries are chatty at INFO.
    for noisy in ("faster_whisper", "httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3", "groq"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def make_progress(*extra_columns: Any) -> Progress:
    columns = extra_columns or (
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TextColumn("eta"),
        TimeRemainingColumn(),
    )
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        *columns,
        console=console,
        transient=False,
    )


_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")


def safe_id(raw: str) -> str:
    """Make an id safe to use as a Windows filename (YouTube ids already are)."""
    s = _ID_RE.sub("_", str(raw)).strip("_")
    if not s:
        raise RichyError(f"Cannot derive a filesystem-safe id from {raw!r}")
    return s


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RichyError(
            f"'{name}' was not found on PATH. Install ffmpeg (see README, 'Install ffmpeg') "
            f"and open a NEW terminal so the updated PATH is picked up."
        )
    return path


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON so a crash never leaves a half-written file (temp file + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def replace_with_retry(src: Path, dst: Path, attempts: int = 15, delay: float = 0.3) -> None:
    """os.replace that waits out Windows' lock on files that are open elsewhere
    (e.g. a clip being streamed to the dashboard or playing in a video player)."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise RichyError(f"{dst.name} is in use by another program (a video player?). Close it and retry.")
            time.sleep(delay)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ffprobe(path: Path) -> dict[str, Any]:
    """Return ffprobe's format+streams info as a dict."""
    exe = require_binary("ffprobe")
    proc = subprocess.run(
        [exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RichyError(f"ffprobe could not read {path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout or "{}")


def media_duration(path: Path) -> float | None:
    try:
        return float(ffprobe(path).get("format", {}).get("duration"))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- child processes
#
# By default children share our console, so Ctrl+C stops ffmpeg together with Python (what you
# want for `clipper render`). Live mode turns on `detach_children()`: children get their own
# process group, so the first Ctrl+C lets richy stop the recorder cleanly and finish clips in
# progress; `kill_children()` is the hard stop.

_detach = False
_children: set[subprocess.Popen] = set()
_children_lock = threading.Lock()


def detach_children(enabled: bool = True) -> None:
    global _detach
    _detach = enabled


def _child_flags() -> int:
    return subprocess.CREATE_NEW_PROCESS_GROUP if (_detach and os.name == "nt") else 0


def spawn(cmd: list[str], **kwargs: Any) -> subprocess.Popen:
    """subprocess.Popen that is tracked (for kill_children) and detached when requested."""
    proc = subprocess.Popen(cmd, creationflags=_child_flags(), **kwargs)
    with _children_lock:
        _children.add(proc)
    return proc


def _forget(proc: subprocess.Popen) -> None:
    with _children_lock:
        _children.discard(proc)


def kill_children() -> None:
    with _children_lock:
        procs = list(_children)
    for p in procs:
        if p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass


def run_ffmpeg(
    args: list[str],
    *,
    description: str,
    duration: float | None = None,
    progress: Progress | None = None,
    cwd: Path | None = None,
) -> None:
    """Run ffmpeg with a progress bar driven by `-progress pipe:1`.

    Pass `progress` to add the bar to an existing display (needed when several ffmpeg
    processes run in parallel, since rich allows only one live display at a time).
    """
    if progress is None:
        with make_progress() as own:
            return run_ffmpeg(args, description=description, duration=duration, progress=own, cwd=cwd)

    exe = require_binary("ffmpeg")
    cmd = [exe, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-progress", "pipe:1", "-nostats", *args]
    log.debug("Running: %s", subprocess.list2cmdline(cmd))

    task = progress.add_task(description, total=duration or None)
    # stderr goes to a temp file so a full pipe can never deadlock us while we read stdout.
    with tempfile.TemporaryFile() as errfile:
        proc = spawn(cmd, stdout=subprocess.PIPE, stderr=errfile, cwd=cwd,
                     text=True, encoding="utf-8", errors="replace")
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                key, _, val = line.strip().partition("=")
                if key == "out_time_us" and duration:
                    try:
                        progress.update(task, completed=min(int(val) / 1e6, duration))
                    except ValueError:
                        pass  # "N/A" before the first frame
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            _forget(proc)
        if rc != 0:
            errfile.seek(0)
            msg = errfile.read().decode("utf-8", errors="replace").strip()[-2000:]
            raise RichyError(f"ffmpeg failed (exit {rc}): {msg or 'no error output'}")
        if duration:
            progress.update(task, completed=duration)


def run_ffmpeg_capture(args: list[str], cwd: Path | None = None) -> str:
    """Run ffmpeg without a progress bar and return its stderr (for analysis filters)."""
    exe = require_binary("ffmpeg")
    cmd = [exe, "-hide_banner", "-nostdin", "-y", *args]
    log.debug("Running: %s", subprocess.list2cmdline(cmd))
    proc = subprocess.run(cmd, capture_output=True, cwd=cwd, text=True, encoding="utf-8", errors="replace",
                          creationflags=_child_flags())
    if proc.returncode != 0:
        raise RichyError(f"ffmpeg failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]}")
    return proc.stderr
