"""Stage 4: cut, reframe to 9:16, burn in animated subtitles, add effects.

Inputs:  data/raw/<id>.mp4, data/transcripts/<id>.json, data/transcripts/<id>_moments.json
Outputs: data/clips/<id>_<n>.mp4      (n = moment rank)
         data/clips/<id>_<n>.json     what the clip was rendered from (used to skip up-to-date clips)
         data/clips/<id>_clips.json   manifest of the last render run
Work:    data/clips/.work/<id>_<n>/   subs.ass

Each clip is a single ffmpeg pass (plus a quick audio-only loudness measurement):
  input seek + re-encode     frame-accurate cut
  style (styles.py)          default: a layout from LAYOUTS, e.g. "stacked" (footage centered in the
                             top 2/3, blurred zoomed copy behind); gameplay: clip over muted background
                             gameplay; facecam: the streamer's webcam over the rest of the gameplay
  zoompan                    zoom-out intro transition + zoom punch at the peak
  ass                        word-by-word highlighted captions, 2-3 words at a time
  amix + loudnorm            whoosh SFX on the intro, then normalize to -14 LUFS (two-pass)

To add a layout: write a function with the same signature as _layout_stacked, register it in
LAYOUTS, add its name to RenderConfig.layout (and a config section if it needs options).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .captions import provider_name as caption_provider
from .config import RenderConfig, Settings, SubtitleConfig
from .detect import moments_path
from .emoji import canvas_size, pick_pops, pop_frames
from .styles import GameplayPick, facecam_graph, find_facecam, gameplay_graph, pick_gameplay, split_heights
from .utils import (
    RichyError,
    ffprobe,
    make_progress,
    read_json,
    replace_with_retry,
    run_ffmpeg,
    run_ffmpeg_capture,
    write_json_atomic,
)

log = logging.getLogger("richy.render")

SFX_EXTS = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
CAPTION_CACHE_VERSION = 2  # bump to re-transcribe cached clip captions (v2: batched whisper + fallback)


class RenderError(RichyError):
    pass


@dataclass
class ClipResult:
    rank: int
    path: Path
    start: float
    end: float
    score: float
    category: str
    reason: str
    status: str  # rendered | skipped | failed
    error: str | None = None


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


# --------------------------------------------------------------------------- layouts

def _layout_stacked(rc: RenderConfig, src: str, out: str) -> str:
    """Footage (at most `fg_region` of the height) centered at `fg_center` of the frame, over a
    blurred, zoomed copy of itself."""
    W, H, L = rc.width, rc.height, rc.stacked
    region = _even(H * L.fg_region)
    cy = H * L.fg_center
    fg_w = _even(W * L.fg_zoom)
    bw, bh = _even(W / 4), _even(H / 4)  # blur at quarter resolution: same look, ~16x cheaper
    blur = min(L.bg_blur, bw // 4, bh // 4)
    bg_chain = f"scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh}"
    if blur > 0:
        bg_chain += f",boxblur={blur}:2"
    if L.bg_darken > 0:
        bg_chain += f",eq=brightness={-L.bg_darken:.3f}"
    return (
        f"[{src}]split=2[lbg][lfg];"
        f"[lbg]{bg_chain},scale={W}:{H},setsar=1[lbg2];"
        f"[lfg]scale={fg_w}:-2,crop='min(iw,{W})':'min(ih,{region})',setsar=1[lfg2];"
        f"[lbg2][lfg2]overlay=x=(W-w)/2:y='max(0,min(H-h,{cy:.1f}-h/2))'[{out}]"
    )


def _layout_crop(rc: RenderConfig, src: str, out: str) -> str:
    """Plain center crop to the output aspect ratio."""
    W, H = rc.width, rc.height
    return (
        f"[{src}]scale={W}:{H}:force_original_aspect_ratio=increase,"
        f"crop={W}:{H}:x='(iw-ow)*{rc.crop.x_center:.3f}':y='(ih-oh)/2',setsar=1[{out}]"
    )


LAYOUTS: dict[str, Callable[[RenderConfig, str, str], str]] = {
    "stacked": _layout_stacked,
    "crop": _layout_crop,
}


# --------------------------------------------------------------------------- effects

def _zoom_expr(rc: RenderConfig, duration: float, peak: float) -> str | None:
    """Zoom factor as an ffmpeg expression of the frame number: intro zoom-out + punch at the peak."""
    fx = rc.effects
    T = f"(in/{rc.fps})"
    parts = []
    if fx.intro_zoom > 0:
        i = fx.intro_seconds
        parts.append(f"if(lt({T},{i:.3f}),{fx.intro_zoom:.4f}*pow(1-{T}/{i:.3f},2),0)")
    if fx.punch_zoom > 0 and 0 < peak < duration:
        P, r, h, d = fx.punch_zoom, fx.punch_in_seconds, fx.punch_hold_seconds, fx.punch_out_seconds
        a, b, c, e = peak - r, peak, peak + h, peak + h + d
        parts.append(
            f"if(between({T},{a:.3f},{b:.3f}),{P:.4f}*({T}-{a:.3f})/{r:.3f},"
            f"if(between({T},{b:.3f},{c:.3f}),{P:.4f},"
            f"if(between({T},{c:.3f},{e:.3f}),{P:.4f}*(1-({T}-{c:.3f})/{d:.3f}),0)))"
        )
    return "1+" + "+".join(parts) if parts else None


def _find_whoosh(cfg: Settings) -> Path | None:
    fx = cfg.render.effects
    if not fx.whoosh:
        return None
    sfx = cfg.paths.sfx_dir
    if fx.whoosh_file:
        p = sfx / fx.whoosh_file
        if not p.exists():
            raise RenderError(f"render.effects.whoosh_file not found: {p}")
        return p
    if sfx.is_dir():
        files = sorted(f for f in sfx.iterdir() if f.suffix.lower() in SFX_EXTS)
        named = [f for f in files if "whoosh" in f.name.lower()]
        if named or files:
            return (named or files)[0]
    log.warning("No whoosh sound found in %s; rendering without it.", sfx)
    return None


# --------------------------------------------------------------------------- subtitles

def _ass_color(hex_color: str) -> str:
    """'#RRGGBB' -> ASS '&H00BBGGRR'."""
    h = hex_color.lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        raise RenderError(f"Invalid color {hex_color!r}; use '#RRGGBB'")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def _ass_time(t: float) -> str:
    cs = max(0, int(round(t * 100)))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _ass_text(word: str, upper: bool) -> str:
    word = word.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")
    return word.upper() if upper else word


def _group_words(words: list[dict[str, Any]], sc: SubtitleConfig) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for w in words:
        if cur:
            text_len = sum(len(x["word"]) + 1 for x in cur) + len(w["word"])
            if (len(cur) >= sc.max_words or text_len > sc.max_chars
                    or w["start"] - cur[-1]["end"] > 0.7 or cur[-1]["word"][-1:] in ".?!"):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def build_ass(words: list[dict[str, Any]], rc: RenderConfig) -> str:
    """ASS subtitles: groups of up to `max_words` words, the word being spoken highlighted."""
    sc = rc.subtitles
    W, H = rc.width, rc.height
    pri, hl, outl = _ass_color(sc.color), _ass_color(sc.highlight_color), _ass_color(sc.outline_color)
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {W}\nPlayResY: {H}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{sc.font},{sc.font_size},{pri},{pri},{outl},&H80000000,"
        f"{-1 if sc.bold else 0},0,0,0,100,100,0,0,1,{sc.outline},{sc.shadow},5,60,60,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    pos = f"\\an5\\pos({W // 2},{int(H * sc.y_position)})"
    lines = []
    groups = _group_words(words, sc)
    for gi, group in enumerate(groups):
        next_start = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else float("inf")
        g_end = max(group[-1]["end"], min(group[-1]["end"] + 0.3, next_start))
        texts = [_ass_text(w["word"], sc.uppercase) for w in group]
        for k, w in enumerate(group):
            ev_start = group[0]["start"] if k == 0 else w["start"]
            ev_end = group[k + 1]["start"] if k + 1 < len(group) else g_end
            if ev_end - ev_start < 0.04:
                continue
            body = " ".join(
                f"{{\\c{hl}}}{t}{{\\c{pri}}}" if j == k else t for j, t in enumerate(texts)
            )
            anim = "\\fscx80\\fscy80\\t(0,90,\\fscx100\\fscy100)" if sc.pop and k == 0 else ""
            lines.append(f"Dialogue: 0,{_ass_time(ev_start)},{_ass_time(ev_end)},Default,,0,0,0,,{{{pos}{anim}}}{body}")
    return header + "\n".join(lines) + "\n"


def _clip_words(transcript: dict[str, Any], start: float, end: float) -> list[dict[str, Any]]:
    """Words overlapping [start, end), shifted so the clip starts at 0."""
    out = []
    for w in transcript.get("words", []):
        if w["end"] <= start or w["start"] >= end or not w["word"].strip():
            continue
        out.append({"word": w["word"], "start": max(0.0, w["start"] - start), "end": min(end, w["end"]) - start})
    return out


# --------------------------------------------------------------------------- ffmpeg graph

def _audio_chain(has_audio: bool, has_sfx: bool, volume: float, out: str) -> str:
    fmt = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    src = f"[0:a]{fmt}[a0]" if has_audio else f"anullsrc=r=48000:cl=stereo[a0]"
    if not has_sfx:
        return f"{src};[a0]anull[{out}]"
    return (f"{src};[1:a]{fmt},volume={volume:.3f}[a1];"
            f"[a0][a1]amix=inputs=2:duration=first:normalize=0[{out}]")


def _measure_loudness(inputs: list[str], audio_graph: str, rc: RenderConfig, post: str = "") -> dict[str, str] | None:
    """Measure the mixed audio (optionally after the `post` filter chain). None if unmeasurable."""
    pre = f"{post}," if post else ""
    graph = f"{audio_graph};[mix]{pre}loudnorm=I={rc.loudness_lufs}:TP={rc.true_peak_db}:LRA=11:print_format=json[out]"
    stderr = run_ffmpeg_capture([*inputs, "-filter_complex", graph, "-map", "[out]", "-vn", "-f", "null", "-"])
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.S)
    if not m:
        return None
    data = json.loads(m.group(0))
    if any(v in ("-inf", "inf", "nan") for v in data.values()):
        return None  # silence: measured values unusable
    return data


def _render_one(
    cfg: Settings,
    video: Path,
    moment: dict[str, Any],
    transcript: dict[str, Any] | None,
    out_path: Path,
    work: Path,
    whoosh: Path | None,
    has_audio: bool,
    threads: int,
    progress: Any,
    src_size: tuple[int, int] = (1920, 1080),
    gameplay: GameplayPick | None = None,
) -> dict[str, Any]:
    rc = cfg.render
    start, end = float(moment["start"]), float(moment["end"])
    dur = end - start
    peak = float(moment["peak"]) - start
    work.mkdir(parents=True, exist_ok=True)
    tag = f"Clip {moment['rank']}"

    # style: which one this clip actually gets (facecam falls back when there's no webcam)
    style, info = rc.style, {}
    crop = None
    if style == "facecam":
        ht, _ = split_heights(rc, rc.facecam.split)
        fc = find_facecam(video, start, dur, rc.facecam, src_size[0], src_size[1], rc.width / ht)
        if fc.crop is None:
            log.warning("%s: no facecam found (%s); using the '%s' style.", tag, fc.reason, rc.facecam.fallback)
            style = rc.facecam.fallback
            info["facecam"] = {"found": False, "reason": fc.reason}
        else:
            crop = fc.crop
            log.info("%s: facecam at %s (%s)", tag, [int(v) for v in crop.as_list()], fc.reason)
            info["facecam"] = {"found": True, "reason": fc.reason, "crop": crop.as_list(),
                               "cam": fc.cam.as_list() if fc.cam else None}
    if style == "gameplay" and gameplay is None:
        raise RenderError("style 'gameplay' needs a background video (see render.gameplay in config.yaml)")
    info["style"] = style
    if style != "default":  # captions + emoji sit around the seam of the split screen
        rc = rc.model_copy(deep=True)
        rc.subtitles.y_position = (rc.gameplay if style == "gameplay" else rc.facecam).caption_y

    inputs = ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video)]
    if whoosh:
        inputs += ["-i", str(whoosh)]
    n_inputs = 2 if whoosh else 1
    style_inputs: list[str] = []
    if style == "gameplay" and gameplay:
        # -an: the background is always muted (its audio is never even decoded)
        style_inputs = ["-an", "-stream_loop", "-1", "-ss", f"{gameplay.start:.3f}", "-i", str(gameplay.path)]
        info["gameplay"] = {"file": gameplay.path.name, "start": gameplay.start}

    # video
    zoom = _zoom_expr(rc, dur, peak)
    v = [f"[0:v]fps={rc.fps},setsar=1[src]"]
    if style == "gameplay":
        v += gameplay_graph(rc, zoom, "src", n_inputs, "laid")
        n_inputs += 1
        last = "laid"
    elif style == "facecam" and crop is not None:
        v += facecam_graph(rc, zoom, "src", crop, "laid")
        last = "laid"
    else:
        v.append(LAYOUTS[rc.layout](rc, "src", "laid"))
        last = "laid"
        if zoom:
            v.append(f"[{last}]zoompan=z='{zoom}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                     f":s={rc.width}x{rc.height}:fps={rc.fps}[zoomed]")
            last = "zoomed"

    words = _clip_words(transcript, start, end) if transcript else []
    # Emoji pop-ups: each is an extra image-sequence input, shifted to its word's time and
    # overlaid above the caption line (after the zoom, so they don't move with it).
    emoji_inputs: list[str] = []
    ec = rc.emoji
    if ec.enabled and words:
        c = canvas_size(ec)
        cy = int(rc.height * rc.subtitles.y_position) - ec.y_offset
        jitter = (-70, 80, -30, 50)
        first_idx = n_inputs
        for k, pop in enumerate(pick_pops(words, ec, dur, moment.get("category"))):
            frames = pop_frames(pop, ec, cfg.paths.emoji_dir, rc.fps)
            if frames is None:
                continue
            idx = first_idx + len(emoji_inputs) // 4
            emoji_inputs += ["-framerate", str(rc.fps), "-i", str(frames / "%03d.png")]
            x = rc.width // 2 + jitter[k % len(jitter)] - c // 2
            v.append(f"[{idx}:v]format=rgba,setpts=PTS-STARTPTS+{pop.t:.3f}/TB[em{k}]")
            v.append(f"[{last}][em{k}]overlay=x={x}:y={cy - c // 2}:eof_action=pass:format=auto[ov{k}]")
            last = f"ov{k}"
            log.debug("emoji %s at %.2fs on '%s'", pop.trigger.emoji, pop.t, pop.word)

    if rc.subtitles.enabled and transcript:
        (work / "subs.ass").write_text(build_ass(words, rc), encoding="utf-8")
        # ffmpeg runs with cwd=work, so the filter only sees relative paths (no Windows "C:" escaping).
        sub = "ass=subs.ass"
        fonts = cfg.paths.fonts_dir
        if fonts.is_dir():
            try:
                sub += ":fontsdir=" + Path(os.path.relpath(fonts, work)).as_posix()
            except ValueError:  # different drive
                log.debug("fonts dir is on another drive; using system fonts only")
        v.append(f"[{last}]{sub}[subbed]")
        last = "subbed"
    v.append(f"[{last}]format=yuv420p[v]")

    # audio
    audio = _audio_chain(has_audio, whoosh is not None, rc.effects.sfx_volume, "mix")
    norm = f"loudnorm=I={rc.loudness_lufs}:TP={rc.true_peak_db}:LRA=11"  # fallback: single-pass
    if has_audio and rc.two_pass_loudnorm:
        m = _measure_loudness(inputs, audio, rc)
        if m:
            # One linear gain to hit the target + a peak limiter. (loudnorm's own second pass
            # switches to dynamic compression whenever a linear gain would clip, which flattens
            # exactly the screams and explosions that made the moment worth clipping.)
            ceiling = 10 ** (rc.true_peak_db / 20)

            def chain(g: float) -> str:
                return f"volume={g:.2f}dB,alimiter=limit={ceiling:.4f}:attack=5:release=80:level=false"

            gain = min(rc.loudness_lufs - float(m["input_i"]), 30.0)
            # The limiter lowers the integrated loudness when it catches big peaks; measure the
            # result once and top up (audio-only, ~1 s).
            m2 = _measure_loudness(inputs, audio, rc, post=chain(gain))
            if m2:
                gain = min(gain + max(0.0, min(rc.loudness_lufs - float(m2["input_i"]), 6.0)), 30.0)
            norm = chain(gain)
    a = f"{audio};[mix]{norm},aresample=48000[a]" if has_audio else f"{audio};[mix]anull[a]"

    tmp = out_path.with_name(out_path.stem + ".tmp.mp4")
    run_ffmpeg(
        [*inputs, *style_inputs, *emoji_inputs, "-filter_complex", ";".join(v) + ";" + a, "-map", "[v]", "-map", "[a]",
         "-c:v", "libx264", "-preset", rc.preset, "-crf", str(rc.crf), "-profile:v", "high",
         "-c:a", "aac", "-b:a", rc.audio_bitrate, "-ar", "48000",
         "-movflags", "+faststart", "-threads", str(threads), "-t", f"{dur:.3f}", str(tmp)],
        description=f"Clip {moment['rank']:>2} ({dur:.0f}s)",
        duration=dur,
        progress=progress,
        cwd=work,
    )
    replace_with_retry(tmp, out_path)  # the dashboard may briefly hold the old file open
    return info


# --------------------------------------------------------------------------- public API

def clip_path(cfg: Settings, video_id: str, rank: int) -> Path:
    return cfg.paths.clips_dir / f"{video_id}_{rank}.mp4"


def _render_signature(cfg: Settings, moment: dict[str, Any], transcript: dict[str, Any] | None,
                      whoosh: Path | None) -> dict[str, Any]:
    return {
        "moment": {k: moment[k] for k in ("start", "end", "peak")},
        "render": cfg.render.model_dump(mode="json", exclude={"workers"}),
        "transcript": transcript.get("created_at") if transcript else None,
        "captions": caption_provider(cfg) if transcript_refined(cfg) else None,
        "whoosh": whoosh.name if whoosh else None,
    }


def transcript_refined(cfg: Settings) -> bool:
    return bool(cfg.captions.provider == "elevenlabs" or cfg.transcribe.clip_model)


def _refine_transcripts(cfg: Settings, video_id: str, video: Path, moments: list[dict[str, Any]],
                        language: str | None,
                        full_words: list[dict[str, Any]] | None = None) -> dict[int, tuple[dict[str, Any], Path]]:
    """Re-transcribe each clip's window for its captions (ElevenLabs Scribe, or whisper
    clip_model as fallback), cached per clip in data/transcripts/<id>.clips/<rank>.json."""
    from datetime import datetime, timezone

    from .captions import CaptionTranscriber

    out_dir = cfg.paths.transcripts_dir / f"{video_id}.clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[int, tuple[dict[str, Any], Path]] = {}
    engine = None
    provider = caption_provider(cfg)
    for m in moments:
        path = out_dir / f"{m['rank']}.json"
        try:
            cached = read_json(path) if path.exists() else None
        except (OSError, ValueError):
            cached = None
        if (cached and cached.get("model") == provider and cached.get("window") == [m["start"], m["end"]]
                and cached.get("version") == CAPTION_CACHE_VERSION):
            result[m["rank"]] = (cached, path)
            continue
        if engine is None:
            engine = CaptionTranscriber(cfg, language=language)
            log.info("Transcribing captions of %d clip(s) with %s...", len(moments), engine.name)
        words = engine.words(video, float(m["start"]), float(m["end"]), reference=full_words)
        data = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": engine.name,
                "version": CAPTION_CACHE_VERSION,
                "window": [m["start"], m["end"]], "language": engine.language, "words": words}
        write_json_atomic(path, data)
        result[m["rank"]] = (data, path)
    return result


def render(
    video_id: str,
    cfg: Settings,
    force: bool = False,
    workers: int | None = None,
    moments: list[dict[str, Any]] | None = None,
    *,
    video: Path | None = None,
    transcript_path: Path | None = None,
    out_dir: Path | None = None,
) -> list[ClipResult]:
    """Render the moments in <id>_moments.json, or just the given `moments`.

    `moments` is used by the dashboard's Regenerate button and by live mode; the manifest is
    then left alone. Live mode also passes its own `video` (a buffer snippet), `transcript_path`
    and `out_dir` (data/clips/live) instead of the data/raw + data/transcripts defaults.
    Outputs are always named <video_id>_<rank>.mp4.
    """
    rc = cfg.render
    # Absolute paths: ffmpeg runs with cwd = the clip's work folder (see _render_one).
    video = (video or cfg.paths.raw_dir / f"{video_id}.mp4").resolve()
    if not video.exists():
        raise RenderError(f"No video at {video}. Run `clipper ingest <url>` first.")
    out_dir = (out_dir or cfg.paths.clips_dir).resolve()
    write_manifest = moments is None
    if moments is None:
        mpath = moments_path(cfg, video_id)
        if not mpath.exists():
            raise RenderError(f"No moments at {mpath}. Run `clipper detect {video_id}` first.")
        moments = read_json(mpath).get("moments", [])
    if not moments:
        log.warning("No moments to render for %s.", video_id)
        return []

    tpath = transcript_path or cfg.paths.transcripts_dir / f"{video_id}.json"
    transcript = read_json(tpath) if tpath.exists() else None
    if rc.subtitles.enabled and transcript is None:
        log.warning("No transcript at %s; rendering without subtitles.", tpath)
    streams = ffprobe(video).get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    vs = next((s for s in streams if s.get("codec_type") == "video"), {})
    src_size = (int(vs.get("width") or 1920), int(vs.get("height") or 1080))
    whoosh = _find_whoosh(cfg)
    cfg.paths.ensure()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = cfg.paths.clips_dir / ".work"

    jobs, results = [], {}
    for m in moments:
        out = out_dir / f"{video_id}_{m['rank']}.mp4"
        sidecar = out.with_suffix(".json")
        sig = _render_signature(cfg, m, transcript, whoosh)
        base = dict(rank=m["rank"], path=out, start=m["start"], end=m["end"], score=m.get("score") or 0.0,
                    category=m.get("category", "none"), reason=m.get("reason", ""))
        if not force and out.exists() and sidecar.exists():
            try:
                if read_json(sidecar).get("signature") == sig:
                    results[m["rank"]] = ClipResult(**base, status="skipped")
                    continue
            except (OSError, ValueError):
                pass
        jobs.append((m, out, sidecar, sig, base))

    n_workers = max(1, min(workers or rc.workers, len(jobs) or 1))
    threads = max(1, (os.cpu_count() or 4) // n_workers)
    log.info("%d clip(s): %d up to date, %d to render with %d worker(s).",
             len(moments), len(results), len(jobs), n_workers)

    # Per-clip transcripts: the full transcript, or (draft + refine mode) a re-transcription of
    # just this clip with transcribe.clip_model. Live clips bring their own and are never refined.
    clip_tr: dict[int, tuple[dict[str, Any] | None, Path]] = {m["rank"]: (transcript, tpath) for m, *_ in jobs}
    if jobs and transcript_refined(cfg) and transcript_path is None and (rc.subtitles.enabled or rc.emoji.enabled):
        # The full transcript is only a valid fallback when the clip is cut from the same file
        # it was made from (not a downloaded section with its own timeline).
        same_file = video == (cfg.paths.raw_dir / f"{video_id}.mp4").resolve()
        clip_tr.update(_refine_transcripts(cfg, video_id, video, [m for m, *_ in jobs],
                                           (transcript or {}).get("language"),
                                           (transcript or {}).get("words") if same_file else None))

    # Background gameplay is picked (and downloaded, the first time) before the progress bars start.
    picks: dict[int, GameplayPick] = {}
    if jobs and (rc.style == "gameplay" or (rc.style == "facecam" and rc.facecam.fallback == "gameplay")):
        for m, *_ in jobs:
            picks[m["rank"]] = pick_gameplay(cfg, f"{video_id}_{m['rank']}_{m['start']}",
                                             float(m["end"]) - float(m["start"]))
    if jobs and rc.style != "default":
        log.info("Style: %s", rc.style)

    if jobs:
        with make_progress() as progress, ThreadPoolExecutor(n_workers) as pool:
            futures = {
                pool.submit(_render_one, cfg, video, m, clip_tr[m["rank"]][0], out,
                            work_root / f"{video_id}_{m['rank']}", whoosh, has_audio, threads, progress,
                            src_size, picks.get(m["rank"])):
                (m, out, sidecar, sig, base)
                for m, out, sidecar, sig, base in jobs
            }
            try:
                for fut in as_completed(futures):
                    m, out, sidecar, sig, base = futures[fut]
                    try:
                        style_info = fut.result()
                    except RichyError as e:
                        log.error("Clip %d failed: %s", m["rank"], e)
                        results[m["rank"]] = ClipResult(**base, status="failed", error=str(e))
                        continue
                    write_json_atomic(sidecar, {
                        "video_id": video_id, "moment": m, "signature": sig,
                        # lets the dashboard re-render the clip without knowing where it came from
                        "source": str(video.resolve()),
                        "transcript_path": str(clip_tr[m["rank"]][1].resolve()),
                        "style": style_info,
                    })
                    results[m["rank"]] = ClipResult(**base, status="rendered")
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

    ordered = [results[k] for k in sorted(results)]
    if write_manifest:
        write_json_atomic(out_dir / f"{video_id}_clips.json", {
            "video_id": video_id,
            "clips": [{**{k: v for k, v in r.__dict__.items() if k != "path"}, "path": str(r.path)} for r in ordered],
        })
    for r in ordered:  # keep work files of failed clips for debugging
        if r.status == "rendered":
            shutil.rmtree(work_root / f"{video_id}_{r.rank}", ignore_errors=True)
    return ordered
