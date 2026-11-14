"""Wires the stages together.

Every stage reads its inputs from and writes its outputs to data/, keyed by video_id, so any
stage can be rerun on its own (`clipper transcribe <id>`) or the whole chain in one go
(`clipper run <url>`). Each stage skips work whose output already exists and is up to date
(detect and render also check that their settings haven't changed), unless force=True.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .detect import Prefetch, detect
from .ingest import ingest
from .render import ClipResult, render
from .transcribe import transcribe

log = logging.getLogger("richy.pipeline")

STAGES = ("ingest", "transcribe", "detect", "render")


@dataclass
class PipelineResult:
    video_id: str
    title: str | None = None
    moments: list[dict[str, Any]] = field(default_factory=list)
    clips: list[ClipResult] = field(default_factory=list)
    stages_run: list[str] = field(default_factory=list)
    stages_skipped: list[str] = field(default_factory=list)


def run(url: str, cfg: Settings, force: bool = False, top: int | None = None,
        dry_run: bool = False) -> PipelineResult:
    def note(stage: str, skipped: bool) -> None:
        (res.stages_skipped if skipped else res.stages_run).append(stage)
        log.info("[%s] %s", stage, "up to date, skipped" if skipped else "done")

    ing = ingest(url, cfg, force=force)
    res = PipelineResult(ing.video_id)
    note("ingest", ing.skipped)

    # Loudness + LLM scoring run in the background while transcription uses the CPU.
    prefetch = Prefetch(ing.video_id, cfg) if not force else None
    if prefetch:
        prefetch.start()
    try:
        tr = transcribe(ing.video_id, cfg, force=force)
    except BaseException:
        if prefetch:
            prefetch.done.set()  # daemon thread: don't wait for it on Ctrl+C / errors
        raise
    if prefetch:
        prefetch.finish(timeout=None)  # let it score the last chunk; detect then finds it all cached
    note("transcribe", tr.skipped)

    det = detect(ing.video_id, cfg, force=force, top=top)
    res.moments = det.moments
    note("detect", det.skipped)

    if dry_run:
        log.info("Dry run: stopping before render.")
        return res

    res.clips = render(ing.video_id, cfg, force=force)
    note("render", bool(res.clips) and all(c.status == "skipped" for c in res.clips))
    return res
