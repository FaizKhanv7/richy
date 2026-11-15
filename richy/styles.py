"""Output styles: how the 9:16 frame is put together.

    default    the `render.layout` layout (stacked / crop), as before
    gameplay   the clip on top, muted background gameplay on the bottom (render.gameplay)
    facecam    the streamer's webcam on top, the rest of the gameplay on the bottom (render.facecam)

Gameplay videos (render.gameplay.urls) are downloaded once, video only, to assets/gameplay/<id>.mp4;
any video file dropped in that folder is used too. Each clip gets a random one at a random point,
seeded by the clip, so re-rendering the same clip gives the same background.

The webcam is found by running OpenCV's face detector on ~16 frames of the clip: the face that
stays in the same place in most frames is the streamer's cam (faces in the game or in a video move
around or come and go). The cam overlay's border is then looked for as a straight edge that stays
put in every frame, and the top panel is cropped from inside it, framed on the face.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import FacecamStyle, RenderConfig, Settings
from .utils import RichyError, _child_flags, ffprobe, media_duration, require_binary

log = logging.getLogger("richy.styles")

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov")
ANALYSIS_W, ANALYSIS_H = 960, 540  # facecam detection runs at this size


class StyleError(RichyError):
    pass


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


# --------------------------------------------------------------------------- gameplay videos

_YT_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([A-Za-z0-9_-]{11})")


def _url_id(url: str) -> str:
    m = _YT_ID.search(url)
    if m:
        return m.group(1)
    return re.sub(r"[^A-Za-z0-9_-]+", "_", url.split("://", 1)[-1])[-60:]


def _local_file(cfg: Settings, vid: str) -> Path | None:
    d = cfg.paths.gameplay_dir
    for ext in VIDEO_EXTS:
        p = d / f"{vid}{ext}"
        if p.exists():
            return p
    return None


def download_gameplay(cfg: Settings, url: str) -> Path:
    """Download one gameplay video (video only, no audio) unless it's already there."""
    vid = _url_id(url)
    have = _local_file(cfg, vid)
    if have:
        return have
    import yt_dlp
    from yt_dlp.utils import DownloadError, ExtractorError

    from .ingest import _DownloadProgress, _explain, _YdlLogger
    from .utils import make_progress

    gc = cfg.render.gameplay
    out = cfg.paths.gameplay_dir
    out.mkdir(parents=True, exist_ok=True)
    h = gc.max_height
    log.info("Downloading background gameplay %s (once; video only)...", url)
    with make_progress() as progress:
        prog = _DownloadProgress(progress)
        opts: dict[str, Any] = {
            "format": f"bv*[height<={h}][ext=mp4]/bv*[height<={h}]/b[height<={h}]/bv*/b",
            "format_sort": [f"res:{h}", "vcodec:h264"],
            "outtmpl": {"default": str(out / f"{vid}.%(ext)s")},
            "noplaylist": True,
            "continuedl": True,
            "retries": cfg.ingest.retries,
            "fragment_retries": cfg.ingest.fragment_retries,
            "concurrent_fragment_downloads": cfg.ingest.concurrent_fragments,
            "noprogress": True,
            "quiet": True,
            "logger": _YdlLogger(),
            "progress_hooks": [prog.hook],
            "ffmpeg_location": require_binary("ffmpeg"),
        }
        if cfg.ingest.cookies_from_browser:
            opts["cookiesfrombrowser"] = (cfg.ingest.cookies_from_browser,)
        if cfg.ingest.cookies_file:
            opts["cookiefile"] = str(cfg.ingest.cookies_file)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
        except (DownloadError, ExtractorError) as e:
            raise StyleError(f"Could not download background gameplay.\n{_explain(e, url)}") from None
    got = _local_file(cfg, vid)
    if not got:
        raise StyleError(f"Downloaded gameplay {url}, but no video file appeared in {out}")
    return got


def gameplay_sources(cfg: Settings) -> list[str | Path]:
    """Configured URLs + any video files in assets/gameplay that aren't one of them."""
    urls = [u.strip() for u in cfg.render.gameplay.urls if u.strip()]
    ids = {_url_id(u) for u in urls}
    d = cfg.paths.gameplay_dir
    local = sorted(p for p in d.iterdir() if p.suffix.lower() in VIDEO_EXTS and p.stem not in ids) if d.is_dir() else []
    return [*urls, *local]


@dataclass
class GameplayPick:
    path: Path
    start: float
    duration: float  # of the whole gameplay video


def pick_gameplay(cfg: Settings, key: str, clip_seconds: float) -> GameplayPick:
    """A random gameplay video and start time, the same every time for the same `key`."""
    sources = gameplay_sources(cfg)
    if not sources:
        raise StyleError(
            "style 'gameplay' needs background gameplay: add YouTube links under render.gameplay.urls "
            f"in config.yaml, or drop video files into {cfg.paths.gameplay_dir}"
        )
    rng = random.Random(key)
    src = rng.choice(sources)
    path = src if isinstance(src, Path) else download_gameplay(cfg, src)
    total = media_duration(path) or 0.0
    skip = cfg.render.gameplay.skip_seconds
    lo, hi = skip, total - skip - clip_seconds
    if hi <= lo:  # short video: start anywhere it fits, else at 0 and loop it
        lo, hi = 0.0, max(0.0, total - clip_seconds)
    return GameplayPick(path, round(rng.uniform(lo, hi), 2) if hi > lo else 0.0, total)


# --------------------------------------------------------------------------- facecam detection

@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float

    def scaled(self, sx: float, sy: float) -> "Box":
        return Box(self.x * sx, self.y * sy, self.w * sx, self.h * sy)

    def as_list(self) -> list[float]:
        return [round(float(v), 1) for v in (self.x, self.y, self.w, self.h)]


@dataclass
class FacecamResult:
    crop: Box | None  # crop of the source frame for the top panel (source pixels)
    cam: Box | None = None  # detected cam overlay box (source pixels)
    face: Box | None = None
    hit_rate: float = 0.0
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"crop": self.crop and self.crop.as_list(), "cam": self.cam and self.cam.as_list(),
                "face": self.face and self.face.as_list(), "hit_rate": self.hit_rate, "reason": self.reason}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "FacecamResult":
        def box(v: Any) -> Box | None:
            return Box(*map(float, v)) if v else None

        return cls(box(d.get("crop")), box(d.get("cam")), box(d.get("face")), float(d.get("hit_rate") or 0),
                   str(d.get("reason") or ""))


def _grab_frames(video: Path, start: float, dur: float, n: int) -> list[Any]:
    import numpy as np

    ffmpeg = require_binary("ffmpeg")
    frames = []
    for i in range(n):
        t = start + dur * (i + 0.5) / n
        raw = subprocess.run(
            [ffmpeg, "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
             "-vf", f"scale={ANALYSIS_W}:{ANALYSIS_H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            capture_output=True, creationflags=_child_flags(),
        ).stdout
        if len(raw) == ANALYSIS_W * ANALYSIS_H * 3:
            frames.append(np.frombuffer(raw, np.uint8).reshape(ANALYSIS_H, ANALYSIS_W, 3))
    return frames


def _faces(frames: list[Any]) -> list[tuple[int, float, float, float]]:
    """(frame index, center x, center y, size) of every face found, frontal or profile."""
    try:
        import cv2
    except ImportError:
        raise StyleError("style 'facecam' needs OpenCV: pip install \"opencv-python-headless<5\"") from None
    root = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if not root or not hasattr(cv2, "CascadeClassifier"):
        raise StyleError("This OpenCV build has no face detector; pip install \"opencv-python-headless<5\"")
    front = cv2.CascadeClassifier(root + "haarcascade_frontalface_default.xml")
    prof = cv2.CascadeClassifier(root + "haarcascade_profileface.xml")
    out = []
    for i, f in enumerate(frames):
        g = cv2.equalizeHist(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        found = []
        for (x, y, w, h) in front.detectMultiScale(g, 1.1, 5, minSize=(24, 24)):
            found.append((x, y, w))
        for (x, y, w, h) in prof.detectMultiScale(g, 1.1, 5, minSize=(24, 24)):
            found.append((x, y, w))
        for (x, y, w, h) in prof.detectMultiScale(cv2.flip(g, 1), 1.1, 5, minSize=(24, 24)):
            found.append((ANALYSIS_W - x - w, y, w))
        for x, y, w in found:
            out.append((i, x + w / 2, y + w / 2, float(w)))
    return out


def _cluster(dets: list[tuple[int, float, float, float]]) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    for i, cx, cy, s in dets:
        for c in clusters:
            if abs(c["cx"] - cx) < 0.6 * c["s"] + 0.3 * s and abs(c["cy"] - cy) < 0.6 * c["s"] + 0.3 * s:
                c["pts"].append((i, cx, cy, s))
                n = len(c["pts"])
                c["cx"] += (cx - c["cx"]) / n
                c["cy"] += (cy - c["cy"]) / n
                c["s"] += (s - c["s"]) / n
                break
        else:
            clusters.append({"cx": cx, "cy": cy, "s": s, "pts": [(i, cx, cy, s)]})
    for c in clusters:
        c["frames"] = len({p[0] for p in c["pts"]})
    return clusters


def _static_edges(frames: list[Any]) -> tuple[Any, Any]:
    """Median over frames of the horizontal/vertical gradient: edges that never move (overlay borders)."""
    import cv2
    import numpy as np

    gx, gy = [], []
    for f in frames:
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
        gx.append(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)))
        gy.append(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)))
    return np.median(np.stack(gx), axis=0), np.median(np.stack(gy), axis=0)


def _find_border(profile: Any, positions: Any) -> int | None:
    """Position of a clear, straight static edge in `profile` (mean edge strength per line)."""
    import numpy as np

    if len(profile) < 3:
        return None
    k = int(np.argmax(profile))
    peak, base = float(profile[k]), float(np.median(profile))
    if peak >= 25 and peak >= 4 * max(base, 1.0):
        return int(positions[k])
    return None


def _cam_box(ex: Any, ey: Any, cx: float, cy: float, s: float) -> Box:
    """The webcam overlay around a face at (cx, cy) of size s, in analysis pixels."""
    import numpy as np

    W, H = ANALYSIS_W, ANALYSIS_H
    reach = 4.5 * s  # cam borders are searched within this distance of the face
    r0, r1 = int(max(0, cy - 0.8 * s)), int(min(H, cy + 0.8 * s))
    c0, c1 = int(max(0, cx - 0.8 * s)), int(min(W, cx + 0.8 * s))

    def side(lo: float, hi: float, vertical: bool, default: float, edge: float, toward_low: bool) -> float:
        lo_i, hi_i = int(max(0, lo)), int(min((W if vertical else H) - 1, hi))
        if hi_i - lo_i < 3:
            return edge
        pos = np.arange(lo_i, hi_i + 1)
        prof = ex[r0:r1, lo_i:hi_i + 1].mean(axis=0) if vertical else ey[lo_i:hi_i + 1, c0:c1].mean(axis=1)
        b = _find_border(prof, pos)
        if b is not None:
            return float(b)
        reached_edge = (lo <= 0) if toward_low else (hi >= (W if vertical else H) - 1)
        return edge if reached_edge else default

    left = side(cx - reach, cx - 0.9 * s, True, cx - 2.2 * s, 0, True)
    right = side(cx + 0.9 * s, cx + reach, True, cx + 2.2 * s, W, False)
    top = side(cy - reach, cy - 0.9 * s, False, cy - 1.6 * s, 0, True)
    bottom = side(cy + 0.9 * s, cy + reach, False, cy + 2.4 * s, H, False)
    return Box(left, top, max(1.0, right - left), max(1.0, bottom - top))


def _frame_on_face(cam: Box, face_cx: float, face_cy: float, s: float, aspect: float) -> Box:
    """Largest crop of `aspect` (w/h) inside `cam`, at most ~4.5 face widths wide, framed on the face."""
    i = 0.04  # stay clear of the overlay's border and anything stuck to it
    cam = Box(cam.x + i * cam.w, cam.y + i * cam.h, cam.w * (1 - 2 * i), cam.h * (1 - 2 * i))
    w = min(cam.w, 4.5 * s, cam.h * aspect)
    h = w / aspect
    x = min(max(face_cx - w / 2, cam.x), cam.x + cam.w - w)
    y = min(max(face_cy + 0.2 * s - h / 2, cam.y), cam.y + cam.h - h)
    return Box(x, y, w, h)


def _center_crop(box: Box, aspect: float) -> Box:
    if box.w / box.h > aspect:
        w = box.h * aspect
        return Box(box.x + (box.w - w) / 2, box.y, w, box.h)
    h = box.w / aspect
    return Box(box.x, box.y + (box.h - h) / 2, box.w, h)


def find_facecam(video: Path, start: float, dur: float, fc: FacecamStyle, src_w: int, src_h: int,
                 aspect: float) -> FacecamResult:
    """Where the webcam is in this stretch of the video, and the crop for the top panel."""
    if fc.region:
        x, y, w, h = fc.region
        cam = Box(x * src_w, y * src_h, w * src_w, h * src_h)
        return FacecamResult(_center_crop(cam, aspect), cam=cam, hit_rate=1.0, reason="render.facecam.region")

    # OpenCV runs in a short-lived child process: used from one of render's worker threads (or
    # inside the long-running dashboard), it deadlocks the process when it exits on Windows.
    args = {"video": str(video), "start": start, "dur": dur, "samples": fc.samples,
            "src_w": src_w, "src_h": src_h, "aspect": aspect}
    try:
        proc = subprocess.run([sys.executable, "-m", "richy.styles", json.dumps(args)], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=600,
                              creationflags=_child_flags())
    except subprocess.TimeoutExpired:
        return FacecamResult(None, reason="facecam detection timed out")
    lines = (proc.stdout or "").strip().splitlines()
    if proc.returncode != 0 or not lines:
        err = (proc.stderr or "").strip().splitlines()
        raise StyleError("Facecam detection failed: " + (err[-1] if err else f"exit code {proc.returncode}"))
    return FacecamResult.from_json(json.loads(lines[-1]))


def _find_in_process(video: Path, start: float, dur: float, samples: int, src_w: int, src_h: int,
                     aspect: float) -> FacecamResult:
    res = _detect(video, start, dur, samples, src_w, src_h, aspect)
    if res.crop is None and "fills the screen" not in res.reason:
        # The streamer may just be looking away during the clip; the cam doesn't move, so look
        # at the minutes around it too.
        wide = _detect(video, max(0.0, start - 60), dur + 120, samples * 2, src_w, src_h, aspect)
        if wide.crop is not None:
            wide.reason += " (in the 2 minutes around the clip)"
            return wide
    return res


def _detect(video: Path, start: float, dur: float, samples: int, src_w: int, src_h: int,
            aspect: float) -> FacecamResult:
    frames = _grab_frames(video, start, dur, samples)
    if len(frames) < 3:
        return FacecamResult(None, reason="could not read frames")
    clusters = _cluster(_faces(frames))
    need = max(3, int(0.3 * len(frames) + 0.999))
    good = [c for c in clusters if c["frames"] >= need]
    if not good:
        best = max((c["frames"] for c in clusters), default=0)
        return FacecamResult(None, reason=f"no face stays in place (best: {best}/{len(frames)} frames)")
    # The streamer's cam: the steadiest face; bigger wins ties (co-streamers' cams are usually smaller).
    c = max(good, key=lambda c: (c["frames"], c["s"]))
    rate = c["frames"] / len(frames)
    if c["s"] > 0.16 * ANALYSIS_W:
        return FacecamResult(None, hit_rate=rate, reason="the camera fills the screen (no separate facecam)")
    ex, ey = _static_edges(frames)
    cam = _cam_box(ex, ey, c["cx"], c["cy"], c["s"])
    crop = _frame_on_face(cam, c["cx"], c["cy"], c["s"], aspect)
    sx, sy = src_w / ANALYSIS_W, src_h / ANALYSIS_H
    face = Box(c["cx"] - c["s"] / 2, c["cy"] - c["s"] / 2, c["s"], c["s"])
    return FacecamResult(crop.scaled(sx, sy), cam=cam.scaled(sx, sy), face=face.scaled(sx, sy), hit_rate=rate,
                         reason=f"face in {c['frames']}/{len(frames)} frames")


def preview_facecam(video: Path, at: float, res: FacecamResult, src_w: int, src_h: int, out: Path) -> Path:
    """Save one frame with the boxes drawn on it (green = top panel, yellow = cam overlay, red = face)."""
    from PIL import Image, ImageDraw

    frames = _grab_frames(video, at, 0.1, 1)
    if not frames:
        raise StyleError(f"Could not read a frame of {video} at {at:.1f}s")
    img = Image.fromarray(frames[0][:, :, ::-1].copy())
    draw = ImageDraw.Draw(img)
    sx, sy = ANALYSIS_W / src_w, ANALYSIS_H / src_h
    for box, color, t in ((res.cam, (255, 220, 0), 2), (res.face, (255, 0, 0), 2), (res.crop, (0, 255, 0), 3)):
        if box:
            b = box.scaled(sx, sy)
            draw.rectangle([b.x, b.y, b.x + b.w, b.y + b.h], outline=color, width=t)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


# --------------------------------------------------------------------------- ffmpeg graphs

def _zoompan(rc: RenderConfig, zoom: str | None, src: str, out: str, w: int, h: int) -> str:
    if not zoom:
        return f"[{src}]null[{out}]"
    return (f"[{src}]zoompan=z='{zoom}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":s={w}x{h}:fps={rc.fps}[{out}]")


def _cover(src: str, out: str, w: int, h: int, x_center: float = 0.5, zoom: float = 1.0) -> str:
    """Scale to cover w x h (optionally zoomed further), crop at x_center."""
    sw, sh = _even(w * zoom), _even(h * zoom)
    return (f"[{src}]scale={sw}:{sh}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h}:x='(iw-ow)*{x_center:.3f}':y='(ih-oh)/2',setsar=1[{out}]")


def split_heights(rc: RenderConfig, split: float) -> tuple[int, int]:
    top = _even(rc.height * split)
    return top, rc.height - top


def gameplay_graph(rc: RenderConfig, zoom: str | None, src: str, bg_input: int, out: str) -> list[str]:
    """Clip on top (cover-cropped), muted gameplay on the bottom."""
    gc = rc.gameplay
    ht, hb = split_heights(rc, gc.split)
    return [
        _cover(src, "gtop0", rc.width, ht, gc.x_center),
        _zoompan(rc, zoom, "gtop0", "gtop", rc.width, ht),
        f"[{bg_input}:v]fps={rc.fps},setsar=1[gbg0]",
        _cover("gbg0", "gbot", rc.width, hb),
        f"[gtop][gbot]vstack=inputs=2,setsar=1[{out}]",
    ]


def facecam_graph(rc: RenderConfig, zoom: str | None, src: str, crop: Box, out: str) -> list[str]:
    """Webcam crop on top, the gameplay (cover-cropped) on the bottom."""
    fc = rc.facecam
    ht, hb = split_heights(rc, fc.split)
    cw, ch = _even(crop.w), _even(crop.h)
    cx, cy = int(crop.x), int(crop.y)
    return [
        f"[{src}]split=2[fsrc1][fsrc2]",
        f"[fsrc1]crop={cw}:{ch}:{cx}:{cy},scale={rc.width}:{ht}:flags=lanczos,setsar=1[ftop0]",
        _zoompan(rc, zoom, "ftop0", "ftop", rc.width, ht),
        _cover("fsrc2", "fbot", rc.width, hb, fc.gameplay_x_center, fc.gameplay_zoom),
        f"[ftop][fbot]vstack=inputs=2,setsar=1[{out}]",
    ]


if __name__ == "__main__":  # facecam detection worker, see find_facecam()
    a = json.loads(sys.argv[1])
    r = _find_in_process(Path(a["video"]), a["start"], a["dur"], a["samples"], a["src_w"], a["src_h"], a["aspect"])
    print(json.dumps(r.to_json()))
    sys.stdout.flush()
    os._exit(0)  # skip interpreter teardown (OpenCV's can hang on Windows)
