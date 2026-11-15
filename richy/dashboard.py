"""Local review dashboard: `clipper dashboard`.

Three tabs over the clip folders:
  To review   data/clips/ and data/clips/live/   Approve / Reject / Regenerate
  Approved    data/approved/                     Show in folder / Back to review
  Rejected    data/rejected/                     Show in folder / Back to review
Approve/Reject *move* the .mp4 (and its .json) into those folders; nothing is ever deleted.
Regenerate re-renders the clip with the current config.yaml (reloaded on every click).
Trim cuts the head/tail or sections out of the middle (the untrimmed render is kept in
data/originals/ so trims can be redone or undone); Download saves the clip through the browser.

A box at the top starts `clipper run <url>` or `clipper live <url>` in the background, so you
don't need a second terminal; their output is kept in data/jobs/<id>.log and shown on the page.
A running live job has a Clip now button (clips the last ~30 s, like pressing C in its terminal).

The page polls every 10 s (faster while something is running), so new clips appear on their own.
Binds to 127.0.0.1 by default: there's no auth, so don't expose it to a network.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from .config import EDITS, SENSITIVITIES, STYLES, Settings, load_config, with_edit, with_style
from .trim import original_path
from .utils import RichyError, console, read_json, replace_with_retry, write_json_atomic

log = logging.getLogger("richy.dashboard")

PAGE = Path(__file__).with_name("dashboard.html")
NAME_RE = re.compile(r"[A-Za-z0-9_-]+_\d+")  # <video_id>_<n>; also blocks path traversal
URL_RE = re.compile(r"https?://\S+", re.I)
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
VIEWS = ("review", "approved", "rejected")


@dataclass
class Job:
    id: str
    kind: str  # run | live
    url: str
    proc: subprocess.Popen
    log_path: Path
    started: float = field(default_factory=time.time)
    stopping: bool = False

    def status(self) -> str:
        rc = self.proc.poll()
        if rc is None:
            return "stopping" if self.stopping else "running"
        return "done" if rc == 0 else ("stopped" if self.stopping else f"failed (exit {rc})")


def _clip_style(meta: dict[str, Any], default: str = "default") -> str:
    """The style a clip was rendered in (what was asked for; a facecam clip without a cam fell back)."""
    style = ((meta.get("signature") or {}).get("render") or {}).get("style")
    return style if style in STYLES else default


def _clip_edit(meta: dict[str, Any]) -> str:
    edit = ((meta.get("signature") or {}).get("render") or {}).get("edit")
    return edit if edit in EDITS else "simple"


def _tail(path: Path, n: int = 14) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 8000))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = [ANSI_RE.sub("", ln).rstrip() for ln in text.replace("\r", "\n").split("\n")]
    return [ln for ln in lines if ln.strip()][-n:]


def create_app(cfg: Settings) -> FastAPI:
    cfg.paths.ensure()
    view_dirs = {
        "review": (cfg.paths.clips_dir, cfg.paths.live_clips_dir),  # VOD clips + live clips
        "approved": (cfg.paths.approved_dir,),
        "rejected": (cfg.paths.rejected_dir,),
    }
    regen: dict[str, str] = {}  # clip name -> "rendering" | "error: ..."
    lock = threading.Lock()
    pool = ThreadPoolExecutor(1, thread_name_prefix="regen")  # one re-render at a time; CPU is the limit
    jobs: dict[str, Job] = {}
    jobs_dir = cfg.paths.data_dir / "jobs"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
        yield
        # Dashboard is closing: stop background jobs (live ones gracefully, so queued clips finish).
        for job in jobs.values():
            if job.proc.poll() is None:
                _stop(job, force=job.kind != "live")

    app = FastAPI(title="richy", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    # ------------------------------------------------------------------ clips
    def clip_file(name: str, view: str = "review") -> Path:
        if not NAME_RE.fullmatch(name) or view not in VIEWS:
            raise HTTPException(404, "No such clip")
        for d in view_dirs[view]:
            path = d / f"{name}.mp4"
            if path.exists():
                return path
        raise HTTPException(404, "No such clip")

    def info(mp4: Path, view: str) -> dict[str, Any]:
        side = mp4.with_suffix(".json")
        try:
            meta = read_json(side) if side.exists() else {}
        except (OSError, ValueError):
            meta = {}
        m = meta.get("moment") or {}
        vid, _, rank = mp4.stem.rpartition("_")
        mtime = int(mp4.stat().st_mtime)
        trim = meta.get("trim") or {}
        has_orig = original_path(cfg, mp4.stem).exists()
        return {
            "name": mp4.stem,
            "view": view,
            "video_id": meta.get("video_id") or vid,
            "rank": m.get("rank") or int(rank),
            "score": m.get("score"),
            "category": m.get("category"),
            "reason": m.get("reason"),
            "start": m.get("start"),
            "end": m.get("end"),
            "url": f"/media/{view}/{mp4.name}?v={mtime}",
            "path": str(mp4),
            "job": regen.get(mp4.stem) if view == "review" else None,
            "can_regenerate": "moment" in meta,
            "style": _clip_style(meta),
            "style_used": (meta.get("style") or {}).get("style") or _clip_style(meta),
            "edit": _clip_edit(meta),
            "beats": len(((meta.get("style") or {}).get("edit") or {}).get("beats") or []) or None,
            "title": m.get("title"),
            "trim": trim.get("keep") if has_orig else None,
            "orig_url": f"/media/{view}/{mp4.name}?orig=1&v={mtime}" if has_orig else None,
            "live": mp4.parent == cfg.paths.live_clips_dir or "session_time" in m,
            "mtime": mtime,
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/clips")
    def list_clips(view: str = "review") -> dict[str, Any]:
        if view not in VIEWS:
            raise HTTPException(400, "Unknown view")
        counts = {v: sum(1 for d in view_dirs[v] for p in d.glob("*.mp4") if not p.name.endswith(".tmp.mp4"))
                  for v in VIEWS}
        mp4s = sorted(p for d in view_dirs[view] for p in d.glob("*.mp4") if not p.name.endswith(".tmp.mp4"))
        return {
            "clips": [info(p, view) for p in mp4s],
            "counts": counts,
            "folders": {v: str(view_dirs[v][0]) for v in VIEWS},
        }

    @app.get("/media/{view}/{filename}")
    def media(view: str, filename: str, orig: bool = False) -> FileResponse:
        name = filename.removesuffix(".mp4")
        path = clip_file(name, view)
        if orig and original_path(cfg, name).exists():  # untrimmed version, for the trim editor
            path = original_path(cfg, name)
        # FileResponse handles Range requests, so the browser can seek.
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.get("/api/clips/{name}/download")
    def download(name: str, view: str = "review") -> FileResponse:
        path = clip_file(name, view)
        return FileResponse(path, media_type="video/mp4", filename=path.name,
                            headers={"Cache-Control": "no-store"})

    def _set_trim(side: Path, keep: list[list[float]] | None) -> None:
        try:
            meta = read_json(side) if side.exists() else {}
        except (OSError, ValueError):
            meta = {}
        if keep:
            meta["trim"] = {"keep": keep}
        else:
            meta.pop("trim", None)
        write_json_atomic(side, meta)

    @app.post("/api/clips/{name}/trim")
    def trim_clip(name: str, view: str = "review", keep: list[list[float]] = Body(..., embed=True)) -> dict[str, Any]:
        """Keep only these [start, end] ranges (seconds in the untrimmed clip). Runs in the background."""
        path = clip_file(name, view)
        if not keep or any(len(r) != 2 for r in keep):
            raise HTTPException(400, "Send keep: [[start, end], ...]")
        with lock:
            if regen.get(name) in ("rendering", "trimming"):
                raise HTTPException(409, "This clip is busy; wait for it to finish.")
            regen[name] = "trimming"

        def work() -> None:
            from . import trim

            try:
                kept = trim.apply(path, name, keep, cfg)
                _set_trim(path.with_suffix(".json"), kept)
                regen.pop(name, None)
            except Exception as e:
                log.exception("Trimming %s failed", name)
                regen[name] = f"error: {e}"

        pool.submit(work)
        return {"ok": True}

    @app.post("/api/clips/{name}/untrim")
    def untrim_clip(name: str, view: str = "review") -> dict[str, Any]:
        from . import trim

        path = clip_file(name, view)
        if regen.get(name) in ("rendering", "trimming"):
            raise HTTPException(409, "This clip is busy; wait for it to finish.")
        try:
            if not trim.restore(path, name, cfg):
                raise HTTPException(400, "This clip isn't trimmed.")
        except RichyError as e:
            raise HTTPException(423, str(e)) from None
        _set_trim(path.with_suffix(".json"), None)
        return {"ok": True}

    def move(path: Path, dest: Path, extra: dict[str, Any] | None = None) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        side = path.with_suffix(".json")
        try:
            if extra is not None and side.exists():
                meta = read_json(side)
                meta.update(extra)
                write_json_atomic(side, meta)
            replace_with_retry(path, dest / path.name)
            if side.exists():
                replace_with_retry(side, dest / side.name)
        except RichyError as e:
            raise HTTPException(423, str(e)) from None
        log.info("%s -> %s", path.name, dest)
        return dest / path.name

    def review_move(name: str, dest: Path) -> dict[str, Any]:
        path = clip_file(name, "review")
        if regen.get(name) in ("rendering", "trimming"):
            raise HTTPException(409, "This clip is busy; wait for it to finish.")
        # Remember where it came from so "Back to review" can put it back there.
        new = move(path, dest, {"review_dir": "live" if path.parent == cfg.paths.live_clips_dir else "vod"})
        regen.pop(name, None)
        return {"ok": True, "path": str(new)}

    @app.post("/api/clips/{name}/approve")
    def approve(name: str) -> dict[str, Any]:
        return review_move(name, cfg.paths.approved_dir)

    @app.post("/api/clips/{name}/reject")
    def reject(name: str) -> dict[str, Any]:
        return review_move(name, cfg.paths.rejected_dir)

    @app.post("/api/clips/{name}/restore")
    def restore(name: str, view: str) -> dict[str, Any]:
        """Back to review: move an approved/rejected clip back where it came from."""
        if view not in ("approved", "rejected"):
            raise HTTPException(400, "Only approved or rejected clips can be restored")
        path = clip_file(name, view)
        try:
            origin = read_json(path.with_suffix(".json")).get("review_dir")
        except (OSError, ValueError):
            origin = None
        dest = cfg.paths.live_clips_dir if origin == "live" else cfg.paths.clips_dir
        return {"ok": True, "path": str(move(path, dest))}

    @app.post("/api/clips/{name}/reveal")
    def reveal(name: str, view: str = "review") -> dict[str, Any]:
        """Open Explorer with the file selected."""
        path = clip_file(name, view)
        if os.name == "nt":
            subprocess.Popen(["explorer", f"/select,{path}"])
        else:
            subprocess.Popen(["xdg-open" if sys.platform != "darwin" else "open", str(path.parent)])
        return {"ok": True}

    @app.post("/api/clips/{name}/regenerate")
    def regenerate(name: str, style: Optional[str] = Body(None, embed=True),
                   edit: Optional[str] = Body(None, embed=True)) -> dict[str, Any]:
        if style is not None and style not in STYLES:
            raise HTTPException(400, f"style must be one of: {', '.join(STYLES)}")
        if edit is not None and edit not in EDITS:
            raise HTTPException(400, f"edit must be one of: {', '.join(EDITS)}")
        path = clip_file(name, "review")
        side = path.with_suffix(".json")
        try:
            meta = read_json(side)
            moment, video_id = meta["moment"], meta["video_id"]
        except (OSError, ValueError, KeyError):
            raise HTTPException(400, "This clip has no sidecar .json, so its source moment is unknown.") from None
        with lock:
            if regen.get(name) in ("rendering", "trimming"):
                raise HTTPException(409, "This clip is busy; wait for it to finish.")
            regen[name] = "rendering"

        def work() -> None:
            try:
                fresh = load_config(cfg.source) if cfg.source else cfg  # pick up config.yaml edits
                # Keep the style the clip was made in, unless the page asked for another one.
                fresh = with_style(fresh, style or _clip_style(meta, fresh.render.style))
                fresh = with_edit(fresh, edit or _clip_edit(meta))
                from .render import render  # imported lazily: keeps dashboard startup fast

                # The sidecar says where the clip came from (data/raw for VODs, the saved
                # buffer snippet for live clips), so both kinds regenerate the same way.
                src, tr = meta.get("source"), meta.get("transcript_path")
                keep = (meta.get("trim") or {}).get("keep")
                result = render(video_id, fresh, force=True, moments=[moment],
                                video=Path(src) if src else None,
                                transcript_path=Path(tr) if tr else None,
                                out_dir=path.parent)
                if result and result[0].status == "failed":
                    regen[name] = f"error: {result[0].error}"
                else:
                    from . import trim

                    trim.forget(name, fresh)  # the old backup is the old render
                    if keep:  # re-apply the user's trim to the fresh render
                        _set_trim(path.with_suffix(".json"), trim.apply(path, name, keep, fresh))
                    regen.pop(name, None)
            except Exception as e:  # report anything to the page instead of losing it in a thread
                log.exception("Regenerating %s failed", name)
                regen[name] = f"error: {e}"

        pool.submit(work)
        return {"ok": True}

    # ------------------------------------------------------------------ background jobs
    def _stop(job: Job, force: bool) -> None:
        if job.proc.poll() is not None:
            return
        if not force and job.kind == "live" and not job.stopping:
            # Like pressing Ctrl+C in its terminal: stop recording, finish queued clips.
            # (A stop file, because console signals can't reach a process without a console.)
            job.stopping = True
            job.log_path.with_suffix(".stop").write_text("stop")
            return
        job.stopping = True
        if os.name == "nt":  # kill the whole tree (ffmpeg, streamlink, ...)
            subprocess.run(["taskkill", "/PID", str(job.proc.pid), "/T", "/F"], capture_output=True)
        else:
            job.proc.kill()

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        out = []
        for job in sorted(jobs.values(), key=lambda j: -j.started):
            lines = _tail(job.log_path, 40)
            # Summary line: the last message that isn't a wrapped continuation or table border.
            last = next((ln for ln in reversed(lines) if ln[:1] not in (" ", "│", "└", "┌", "├", "┃", "━")), "")
            out.append({"id": job.id, "kind": job.kind, "url": job.url, "status": job.status(),
                        "elapsed": int(time.time() - job.started), "log": lines, "last": last,
                        "log_path": str(job.log_path)})
        return {"jobs": out}

    @app.post("/api/jobs")
    def start_job(url: str = Body(...), kind: str = Body("run"), top: Optional[int] = Body(None),
                  start: Optional[str] = Body(None), end: Optional[str] = Body(None),
                  style: Optional[str] = Body(None), length: Optional[float] = Body(None),
                  sensitivity: Optional[str] = Body(None), edit: Optional[str] = Body(None)) -> dict[str, Any]:
        url = url.strip()
        if sensitivity is not None and sensitivity not in SENSITIVITIES:
            raise HTTPException(400, f"sensitivity must be one of: {', '.join(SENSITIVITIES)}")
        if edit is not None and edit not in EDITS:
            raise HTTPException(400, f"edit must be one of: {', '.join(EDITS)}")
        if length is not None and not 5 <= length <= 180:
            raise HTTPException(400, "Clip length must be between 5 and 180 seconds.")
        if style is not None and style not in STYLES:
            raise HTTPException(400, f"style must be one of: {', '.join(STYLES)}")
        if not URL_RE.fullmatch(url):
            raise HTTPException(400, "Paste a full http(s) link.")
        if kind not in ("run", "live", "clip"):
            raise HTTPException(400, "kind must be 'run', 'live' or 'clip'")
        if kind == "clip":
            from .manual import ManualClipError, parse_time

            try:
                t0, t1 = parse_time(start or ""), parse_time(end or "")
            except ManualClipError as e:
                raise HTTPException(400, str(e)) from None
            if t1 <= t0:
                raise HTTPException(400, "The end time must be after the start time.")
        elif any(j.url == url and j.kind == kind and j.proc.poll() is None for j in jobs.values()):
            raise HTTPException(409, "That link is already running.")
        jobs_dir.mkdir(parents=True, exist_ok=True)
        job_id = time.strftime("%Y%m%d_%H%M%S") + f"_{kind}"
        cmd = [sys.executable, "-m", "richy"]
        if cfg.source:
            cmd += ["-c", str(cfg.source)]
        cmd += [kind, url]
        if kind == "clip":
            cmd += [str(start).strip(), str(end).strip()]
        if kind == "run" and top:
            cmd += ["--top", str(int(top))]
        if style:
            cmd += ["--style", style]
        if length and kind in ("run", "live"):  # an exact-range clip has its own length
            cmd += ["--length", f"{float(length):g}"]
        if sensitivity and kind in ("run", "live"):
            cmd += ["--sensitivity", sensitivity]
        if edit:
            cmd += ["--edit", edit]
        log_path = jobs_dir / f"{job_id}.log"
        env = {**os.environ, "COLUMNS": "140", "PYTHONUNBUFFERED": "1",
               "RICHY_STOP_FILE": str(log_path.with_suffix(".stop")),
               "RICHY_CLIP_FILE": str(log_path.with_suffix(".clip"))}
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
        with open(log_path, "wb") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env=env, creationflags=flags,
                                    cwd=str(cfg.source.parent) if cfg.source else None)
        jobs[job_id] = Job(job_id, kind, url, proc, log_path)
        log.info("Started %s job %s: %s", kind, job_id, url)
        return {"ok": True, "id": job_id}

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "No such job")
        _stop(job, force=job.stopping or job.kind != "live")
        return {"ok": True, "status": job.status()}

    @app.post("/api/jobs/{job_id}/clip")
    def clip_now(job_id: str) -> dict[str, Any]:
        """Live job: clip what just happened (the session picks the file up within a second)."""
        job = jobs.get(job_id)
        if not job or job.kind != "live":
            raise HTTPException(404, "No such live job")
        if job.proc.poll() is not None or job.stopping:
            raise HTTPException(409, "That session isn't recording anymore.")
        job.log_path.with_suffix(".clip").write_text(str(time.time()))
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/dismiss")
    def dismiss_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job and job.proc.poll() is None:
            raise HTTPException(409, "Stop it first.")
        jobs.pop(job_id, None)
        return {"ok": True}

    return app


def serve(cfg: Settings, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn

    app = create_app(cfg)
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    console.print(f"Dashboard: [bold]{url}[/]   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
