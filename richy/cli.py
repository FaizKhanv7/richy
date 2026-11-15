"""Command-line interface: `clipper <command>` (also installed as `richy`)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Callable, Optional, TypeVar

import typer
from rich.markup import escape
from rich.table import Table

from . import __version__
from .config import EDITS, SENSITIVITIES, STYLES, Settings, load_config, with_edit, with_length, with_sensitivity, with_style
from .utils import RichyError, console, get_env, setup_logging

app = typer.Typer(
    name="clipper",
    help="richy: turn long videos and streams into short vertical clips.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

T = TypeVar("T")


def _guard(fn: Callable[[], T]) -> T:
    """Turn expected failures into a clean message + exit code instead of a traceback."""
    try:
        return fn()
    except RichyError as e:
        console.print(f"[bold red]Error:[/] {escape(str(e))}", highlight=False)
        raise typer.Exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/] Rerun the same command to resume.")
        raise typer.Exit(130)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[Optional[Path], typer.Option("--config", "-c", help="Path to config.yaml")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging")] = False,
) -> None:
    cfg = _guard(lambda: load_config(config))
    setup_logging("DEBUG" if verbose else cfg.log_level)
    ctx.obj = cfg


def _cfg(ctx: typer.Context, style: str | None = None, length: float | None = None,
         sensitivity: str | None = None, edit: str | None = None) -> Settings:
    return _guard(lambda: with_edit(with_sensitivity(with_length(with_style(ctx.obj, style), length), sensitivity), edit))


LengthOpt = Annotated[Optional[float], typer.Option(
    "--length", "-l", min=5, max=180,
    help="Target clip length in seconds, e.g. 20 or 60 (default: detect.clip_seconds; unset = 15-55 s, picked per clip)")]


StyleOpt = Annotated[Optional[str], typer.Option(
    "--style", "-s", help=f"Output style: {' | '.join(STYLES)} (default: render.style in config.yaml)")]

SensOpt = Annotated[Optional[str], typer.Option(
    "--sensitivity", "-S",
    help=f"How easily a moment counts: {' | '.join(SENSITIVITIES)}. normal = best moments only; high = 2-3x more "
         "clips; max = every reaction, first impressions (launch streams). Default: sensitivity in config.yaml")]

EditOpt = Annotated[Optional[str], typer.Option(
    "--edit", "-e",
    help=f"{' | '.join(EDITS)}. advanced = stitched beats, mood music, facecam/gameplay switches, hook title "
         "(default: render.edit in config.yaml)")]


@app.command()
def ingest(
    ctx: typer.Context,
    url: Annotated[str, typer.Argument(help="YouTube or Twitch VOD URL")],
    force: Annotated[bool, typer.Option("--force", "-f", help="Re-download even if it exists")] = False,
) -> None:
    """Download a VOD to data/raw/<video_id>.mp4 (+ metadata .json)."""
    from .ingest import ingest as do_ingest

    res = _guard(lambda: do_ingest(url, _cfg(ctx), force=force))
    console.print(f"[green]OK[/] {res.video_path}")
    console.print(f"Next: [bold]clipper transcribe {res.video_id}[/]")


@app.command()
def transcribe(
    ctx: typer.Context,
    video_id: Annotated[str, typer.Argument(help="Id from data/raw/<video_id>.mp4")],
    force: Annotated[bool, typer.Option("--force", "-f", help="Discard progress and start over")] = False,
) -> None:
    """Word-level transcript to data/transcripts/<video_id>.json (resumable)."""
    from .transcribe import transcribe as do_transcribe

    res = _guard(lambda: do_transcribe(video_id, _cfg(ctx), force=force))
    console.print(f"[green]OK[/] {res.transcript_path}")


def _fmt_time(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _moments_table(moments: list[dict]) -> Table:
    t = Table(title="Highlight moments", show_lines=False, expand=True)
    t.add_column("#", justify="right", no_wrap=True)
    t.add_column("Score", justify="right", no_wrap=True)
    t.add_column("Clip", no_wrap=True)
    t.add_column("Type", no_wrap=True)
    t.add_column("Why", ratio=1)
    for m in moments:
        t.add_row(str(m["rank"]), f"{m['score']:.1f}", f"{_fmt_time(m['start'])}-{_fmt_time(m['end'])}",
                  m.get("category", ""), escape(m.get("reason", "")))
    return t


def _clips_table(clips: list) -> Table:
    t = Table(title="Clips", expand=True)
    t.add_column("#", justify="right", no_wrap=True)
    t.add_column("Score", justify="right", no_wrap=True)
    t.add_column("Source", no_wrap=True)
    t.add_column("Status", no_wrap=True)
    t.add_column("File", ratio=1, overflow="fold")
    colors = {"rendered": "green", "skipped": "cyan", "failed": "red"}
    for c in clips:
        t.add_row(str(c.rank), f"{c.score:.1f}", f"{_fmt_time(c.start)}-{_fmt_time(c.end)}",
                  f"[{colors.get(c.status, 'white')}]{c.status}[/]",
                  escape(str(c.path)) if c.status != "failed" else escape(c.error or ""))
    return t


@app.command()
def detect(
    ctx: typer.Context,
    video_id: Annotated[str, typer.Argument(help="Id from data/raw/<video_id>.mp4")],
    top: Annotated[Optional[int], typer.Option("--top", "-n", min=1, help="How many moments to keep")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Recompute even if up to date")] = False,
    length: LengthOpt = None,
    sensitivity: SensOpt = None,
) -> None:
    """Rank highlight moments -> data/transcripts/<video_id>_moments.json."""
    from .detect import detect as do_detect

    cfg = _cfg(ctx, length=length, sensitivity=sensitivity)
    res = _guard(lambda: do_detect(video_id, cfg, force=force, top=top))
    console.print(_moments_table(res.moments))
    console.print(f"[green]OK[/] {res.moments_path}")
    console.print(f"Next: [bold]clipper render {video_id}[/]")


@app.command()
def render(
    ctx: typer.Context,
    video_id: Annotated[str, typer.Argument(help="Id from data/raw/<video_id>.mp4")],
    workers: Annotated[Optional[int], typer.Option("--workers", "-w", min=1, help="Clips in parallel")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Re-render clips that are up to date")] = False,
    style: StyleOpt = None,
    edit: EditOpt = None,
) -> None:
    """Render every moment to data/clips/<video_id>_<n>.mp4."""
    from .render import render as do_render

    cfg = _cfg(ctx, style, edit=edit)
    clips = _guard(lambda: do_render(video_id, cfg, force=force, workers=workers))
    console.print(_clips_table(clips))
    if any(c.status == "failed" for c in clips):
        raise typer.Exit(1)


@app.command()
def run(
    ctx: typer.Context,
    url: Annotated[str, typer.Argument(help="YouTube or Twitch VOD URL")],
    top: Annotated[Optional[int], typer.Option("--top", "-n", min=1, help="How many moments/clips")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Stop after detection and print the moments")] = False,
    force: Annotated[bool, typer.Option("--force", "-f", help="Redo every stage")] = False,
    style: StyleOpt = None,
    length: LengthOpt = None,
    sensitivity: SensOpt = None,
    edit: EditOpt = None,
) -> None:
    """ingest -> transcribe -> detect -> render, skipping stages that are already done."""
    from .pipeline import run as do_run

    cfg = _cfg(ctx, style, length, sensitivity, edit)
    res = _guard(lambda: do_run(url, cfg, force=force, top=top, dry_run=dry_run))
    console.print()
    if dry_run:
        console.print(_moments_table(res.moments))
        console.print(f"Dry run: nothing rendered. Render with [bold]clipper render {res.video_id}[/]")
        return
    console.print(_clips_table(res.clips))
    ok = sum(c.status != "failed" for c in res.clips)
    console.print(f"[green]OK[/] {ok}/{len(res.clips)} clips for {res.video_id} "
                  f"(skipped stages: {', '.join(res.stages_skipped) or 'none'})")
    if ok < len(res.clips):
        raise typer.Exit(1)


@app.command()
def clip(
    ctx: typer.Context,
    source: Annotated[str, typer.Argument(help="VOD URL, or a video id already in data/raw/")],
    start: Annotated[str, typer.Argument(help="Start time: 1:23:45, 83:45 or seconds")],
    end: Annotated[str, typer.Argument(help="End time: 1:24:20, 84:20 or seconds")],
    title: Annotated[Optional[str], typer.Option("--title", "-t", help="Optional title shown in the dashboard")] = None,
    style: StyleOpt = None,
    edit: EditOpt = None,
) -> None:
    """Clip an exact time range (downloads only that part if needed), with captions."""
    from .manual import make_clip

    cfg = _cfg(ctx, style, edit=edit)
    res = _guard(lambda: make_clip(source, start, end, cfg, title=title))
    console.print(f"[green]OK[/] {res.path}")


@app.command()
def live(
    ctx: typer.Context,
    url: Annotated[str, typer.Argument(help="Twitch channel / YouTube live URL (or a local file to replay)")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Log triggers only; don't make clips")] = False,
    no_chat: Annotated[bool, typer.Option("--no-chat", help="Ignore chat; trigger on audio only")] = False,
    speed: Annotated[float, typer.Option("--speed", min=0.25, max=16,
                                         help="Replay speed for a local file (tuning thresholds)")] = 1.0,
    style: StyleOpt = None,
    length: LengthOpt = None,
    sensitivity: SensOpt = None,
    edit: EditOpt = None,
) -> None:
    """Record a live stream and clip chat/audio spikes as they happen -> data/clips/live/.

    Press C in this window to clip what just happened yourself."""
    from .live import run_live

    cfg = _cfg(ctx, style, length, sensitivity, edit)
    _guard(lambda: run_live(url, cfg, speed=speed, dry_run=dry_run, use_chat=not no_chat))


@app.command()
def gameplay(ctx: typer.Context) -> None:
    """Download the background gameplay videos (render.gameplay.urls) now instead of on first use."""
    from .styles import download_gameplay, gameplay_sources

    cfg = _cfg(ctx)
    sources = gameplay_sources(cfg)
    if not sources:
        console.print(f"No gameplay yet: add YouTube links under render.gameplay.urls in config.yaml, "
                      f"or drop video files into {cfg.paths.gameplay_dir}")
        raise typer.Exit(1)
    for src in sources:
        path = src if isinstance(src, Path) else _guard(lambda: download_gameplay(cfg, src))
        console.print(f"[green]OK[/] {path}")


@app.command()
def facecam(
    ctx: typer.Context,
    video_id: Annotated[str, typer.Argument(help="Id from data/raw/<video_id>.mp4")],
    at: Annotated[str, typer.Argument(help="Where to look: 1:23:45, 83:45 or seconds")],
    seconds: Annotated[float, typer.Option("--seconds", help="Length of the stretch analysed")] = 30.0,
) -> None:
    """Check facecam detection: prints the webcam box and saves a preview image with it drawn on."""
    from .manual import parse_time
    from .render import _even
    from .styles import find_facecam, preview_facecam
    from .utils import ffprobe

    cfg = _cfg(ctx)
    video = cfg.paths.raw_dir / f"{video_id}.mp4"
    if not video.exists():
        console.print(f"[bold red]Error:[/] no video at {video}")
        raise typer.Exit(1)
    t = _guard(lambda: parse_time(at))
    vs = next((s for s in _guard(lambda: ffprobe(video)).get("streams", []) if s.get("codec_type") == "video"), {})
    w, h = int(vs.get("width") or 1920), int(vs.get("height") or 1080)
    rc = cfg.render
    aspect = rc.width / _even(rc.height * rc.facecam.split)
    res = _guard(lambda: find_facecam(video, t, seconds, rc.facecam, w, h, aspect))
    out = cfg.paths.clips_dir / ".work" / f"facecam_{video_id}_{int(t)}.png"
    _guard(lambda: preview_facecam(video, t + seconds / 2, res, w, h, out))
    if res.crop:
        r = res.cam or res.crop
        frac = [round(r.x / w, 3), round(r.y / h, 3), round(r.w / w, 3), round(r.h / h, 3)]
        console.print(f"[green]Facecam found[/] ({res.reason}). Top panel crop: {[int(v) for v in res.crop.as_list()]} px")
        console.print(f"To pin it, put this in config.yaml under render.facecam:  region: {frac}")
    else:
        console.print(f"[yellow]No facecam[/]: {res.reason}")
    console.print(f"Preview: {out}  (green = top panel, yellow = cam overlay, red = face)")


@app.command()
def dashboard(
    ctx: typer.Context,
    port: Annotated[int, typer.Option("--port", "-p", help="Port to serve on")] = 8765,
    host: Annotated[str, typer.Option("--host", help="Interface to bind (keep 127.0.0.1; no auth)")] = "127.0.0.1",
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="Open the browser")] = True,
) -> None:
    """Review clips in the browser: approve, reject, regenerate."""
    from .dashboard import serve

    _guard(lambda: serve(_cfg(ctx), host=host, port=port, open_browser=open_browser))


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check that Python, ffmpeg, yt-dlp and faster-whisper are installed correctly."""
    cfg = _cfg(ctx)
    ok = True

    def row(good: bool, name: str, detail: str) -> None:
        nonlocal ok
        ok &= good
        mark = "[green]OK  [/]" if good else "[red]FAIL[/]"
        console.print(f"{mark} {name:<15} {detail}", highlight=False)

    py_ok = sys.version_info >= (3, 11)
    row(py_ok, "python", f"{platform.python_version()} ({sys.executable})")

    for exe in ("ffmpeg", "ffprobe"):
        path = shutil.which(exe)
        if path:
            out = subprocess.run([path, "-version"], capture_output=True, text=True).stdout.splitlines()
            row(True, exe, f"{out[0] if out else '?'}  ({path})")
        else:
            row(False, exe, "not found on PATH (see README: Install ffmpeg)")

    deno = shutil.which("deno")
    row(bool(deno), "deno", deno or "not found on PATH; YouTube downloads may miss formats (see README step 3)")

    for mod in ("yt_dlp", "faster_whisper", "ctranslate2", "streamlink", "groq"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", None) or getattr(getattr(m, "version", None), "__version__", "?")
            row(True, mod, str(ver))
        except Exception as e:  # ImportError, or DLL load failures on Windows
            row(False, mod, f"{type(e).__name__}: {e}")

    key_env = cfg.detect.llm.api_key_env
    if cfg.detect.llm.enabled:
        row(bool(get_env(key_env)), key_env,
            "set" if get_env(key_env) else "not set; needed by `detect` (see README)")
    if cfg.captions.provider == "elevenlabs":
        el_env = cfg.captions.elevenlabs.api_key_env
        has = bool(get_env(el_env))
        # Not fatal when whisper fallback is on: captions still work, just with local whisper.
        row(has or cfg.captions.fallback_to_whisper, el_env,
            f"set (captions: ElevenLabs {cfg.captions.elevenlabs.model})" if has
            else "not set; captions fall back to local whisper (see README)")
    sfx = cfg.paths.sfx_dir
    has_sfx = sfx.is_dir() and any(f.suffix.lower() in (".wav", ".mp3", ".ogg", ".flac", ".m4a") for f in sfx.iterdir())
    row(has_sfx or not cfg.render.effects.whoosh, "sfx", str(sfx) if has_sfx else f"no sound files in {sfx}")
    row(True, "richy", __version__)
    row(True, "config", str(cfg.source) if cfg.source else "defaults (no config.yaml found)")
    row(True, "data_dir", str(cfg.paths.data_dir.resolve()))
    if not ok:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
