"""All tunables in one pydantic model, loaded from config.yaml.

Lookup order: --config PATH, then $RICHY_CONFIG, then ./config.yaml, then built-in defaults.
Relative `paths.data_dir` is resolved against the config file's folder (or the CWD if no file).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .utils import RichyError


class _Section(BaseModel):
    # Typos in config.yaml should fail loudly instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Section):
    data_dir: Path = Path("data")
    assets_dir: Path = Path("assets")

    @property
    def sfx_dir(self) -> Path:
        return self.assets_dir / "sfx"

    @property
    def fonts_dir(self) -> Path:
        return self.assets_dir / "fonts"

    @property
    def emoji_dir(self) -> Path:
        return self.assets_dir / "emoji"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def transcripts_dir(self) -> Path:
        return self.data_dir / "transcripts"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def live_dir(self) -> Path:
        return self.data_dir / "live"

    @property
    def live_clips_dir(self) -> Path:
        return self.clips_dir / "live"

    @property
    def approved_dir(self) -> Path:
        return self.data_dir / "approved"

    @property
    def rejected_dir(self) -> Path:
        return self.data_dir / "rejected"

    def ensure(self) -> None:
        for d in (self.raw_dir, self.transcripts_dir, self.clips_dir, self.approved_dir, self.rejected_dir,
                  self.live_dir, self.live_clips_dir):
            d.mkdir(parents=True, exist_ok=True)


class IngestConfig(_Section):
    max_height: int = Field(1080, ge=144, le=4320, description="Best video up to this height")
    prefer_h264: bool = Field(
        True, description="Prefer H.264/AAC at equal resolution: far cheaper to decode on CPU than VP9/AV1"
    )
    retries: int = Field(10, ge=0)
    fragment_retries: int = Field(10, ge=0)
    concurrent_fragments: int = Field(4, ge=1, le=16, description="Parallel HLS/DASH fragment downloads")
    rate_limit: Optional[str] = Field(None, description="e.g. '5M' to cap at 5 MB/s")
    cookies_from_browser: Optional[str] = Field(
        None, description="e.g. 'firefox' to use your own login for members-only/age-restricted VODs"
    )
    cookies_file: Optional[Path] = None


class TranscribeConfig(_Section):
    model: str = Field("base", description="Full-video pass, used to find moments (fast draft)")
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = Field(0, ge=0, description="0 = let CTranslate2 decide")
    model_dir: Optional[Path] = Field(None, description="Where to cache models (default: HF cache)")
    clip_model: Optional[str] = Field(
        "small", description="Re-transcribe each rendered clip with this model for better captions "
                          "(lets `model` be a fast draft model like base for long VODs)")
    language: Optional[str] = Field(
        None, description="e.g. 'en'. None = detect on the first chunk, then lock for the rest"
    )
    beam_size: int = Field(1, ge=1, description="1 is ~1.5x faster than 5 with near-identical text when batched")
    batched: bool = Field(True, description="Decode several speech segments at once (much faster on CPU)")
    batch_size: int = Field(8, ge=1, le=32, description="Segments per batch when batched (RAM grows with it)")
    vad_filter: bool = Field(True, description="Skip silence; reduces hallucinations on quiet/music parts")
    condition_on_previous_text: bool = True
    carry_prompt: bool = Field(True, description="Seed each chunk with the tail of the previous chunk's text")
    chunk_minutes: float = Field(10.0, ge=0.5)
    boundary_search_seconds: float = Field(
        15.0, ge=0, description="Snap each chunk cut to the quietest point within +/- this many seconds"
    )
    chunk_padding_seconds: float = Field(
        1.0, ge=0, description="Extra audio context on each side of a chunk (words are owned by start time)"
    )
    keep_audio: bool = Field(False, description="Keep the 16 kHz wav after a successful transcription")


class LLMConfig(_Section):
    enabled: bool = Field(True, description="False = skip transcript scoring (energy/chat only)")
    model: str = Field("openai/gpt-oss-120b", description="Any Groq chat model id")
    api_key_env: str = Field("GROQ_API_KEY", description="Env var holding the Groq API key")
    reasoning_effort: Optional[Literal["low", "medium", "high"]] = Field(
        "low", description="Only sent to reasoning models (gpt-oss, qwen3); null to omit"
    )
    structured_output: bool = Field(True, description="Use strict JSON-schema output (falls back to JSON mode)")
    temperature: float = Field(0.2, ge=0, le=2)
    window_seconds: float = Field(30.0, ge=5)
    stride_seconds: float = Field(30.0, ge=1, description="Window step; < window_seconds means overlap (costs more tokens)")
    batch_size: int = Field(20, ge=1, le=50, description="Windows per request (bigger = less prompt overhead)")
    concurrency: int = Field(2, ge=1, le=8, description="Parallel requests (mind your Groq rate limits)")
    min_words: int = Field(6, ge=0, description="Windows with fewer words are scored 0 without asking")
    max_retries: int = Field(5, ge=0)
    timeout_seconds: float = Field(90.0, gt=0)


class SignalWeights(_Section):
    llm: float = Field(0.6, ge=0)
    energy: float = Field(0.25, ge=0)
    chat: float = Field(0.15, ge=0)


class DetectConfig(_Section):
    top_n: int = Field(15, ge=1)
    pre_seconds: float = Field(25.0, ge=0, description="Clip start = peak - pre_seconds")
    post_seconds: float = Field(10.0, ge=0, description="Clip end = peak + post_seconds")
    min_score: float = Field(2.0, ge=0, le=10, description="Drop moments whose combined score (0-10) is below this")
    weights: SignalWeights = Field(default_factory=SignalWeights)
    energy_baseline_seconds: float = Field(60.0, ge=5, description="Rolling window for the loudness baseline")
    energy_spike_z: float = Field(2.0, gt=0, description="z-score above the baseline that counts as a spike")
    chat_baseline_seconds: float = Field(120.0, ge=5)
    chat_smooth_seconds: float = Field(5.0, ge=1)
    chat_spike_z: float = Field(2.0, gt=0)
    llm: LLMConfig = Field(default_factory=LLMConfig)


class StackedLayout(_Section):
    """Footage centered in the top part, blurred zoomed copy of the same footage behind everything."""

    fg_region: float = Field(2 / 3, gt=0.2, le=1, description="Fraction of the height the footage is centered in")
    fg_zoom: float = Field(1.0, ge=1, le=3, description=">1 crops the sides to make the footage bigger")
    bg_blur: int = Field(12, ge=0, le=50)
    bg_darken: float = Field(0.15, ge=0, le=1)


class CropLayout(_Section):
    """Plain center crop to 9:16 (good for vertical-friendly footage / facecam-only)."""

    x_center: float = Field(0.5, ge=0, le=1, description="Horizontal crop center, 0 = left, 1 = right")


class SubtitleConfig(_Section):
    enabled: bool = True
    font: str = "Arial Black"
    font_size: int = Field(96, ge=10)
    bold: bool = True
    uppercase: bool = True
    color: str = "#FFFFFF"
    highlight_color: str = "#FFE600"
    outline_color: str = "#000000"
    outline: float = Field(6, ge=0)
    shadow: float = Field(3, ge=0)
    max_words: int = Field(3, ge=1, le=6)
    max_chars: int = Field(14, ge=4, description="Start a new group before a line gets longer than this")
    y_position: float = Field(0.77, gt=0, lt=1, description="Vertical center of the text, as a fraction of height")
    pop: bool = Field(True, description="Small scale-up when each group appears and on the active word")


class EmojiTrigger(_Section):
    emoji: str = Field(description="The emoji to show (drawn from the emoji font unless assets/emoji/<name>.png exists)")
    words: list[str] = Field(description="Words or short phrases that trigger it (case/punctuation ignored)")


def _default_emoji_triggers() -> dict[str, "EmojiTrigger"]:
    t = {
        "laugh": ("😂", ["lol", "lmao", "lmfao", "haha", "hahaha", "funny", "hilarious", "laughing", "joke"]),
        "fire": ("🔥", ["fire", "insane", "lit", "sick", "goated", "cooking", "heat"]),
        "shock": ("😱", ["no way", "oh my god", "omg", "shocked", "scary", "scared", "terrifying", "what the"]),
        "skull": ("💀", ["dead", "died", "dying", "skull", "rip", "killed"]),
        "money": ("💰", ["money", "cash", "dollars", "rich", "paid", "million", "bucks"]),
        "win": ("🏆", ["win", "won", "winner", "victory", "champion", "clutch", "gg"]),
        "love": ("❤️", ["love", "heart", "cute", "adorable"]),
        "eyes": ("👀", ["sus", "suspicious", "look at", "watch this", "wait what"]),
        "hundred": ("💯", ["facts", "exactly", "hundred percent", "for real", "fr"]),
        "clap": ("👏", ["congrats", "congratulations", "amazing", "perfect", "applause", "respect"]),
        "angry": ("😡", ["angry", "mad", "furious", "rage", "pissed"]),
        "brain": ("🧠", ["genius", "smart", "big brain", "brain"]),
    }
    return {k: EmojiTrigger(emoji=e, words=w) for k, (e, w) in t.items()}


class EmojiConfig(_Section):
    """Emoji that pop up above the captions when certain words are spoken."""

    enabled: bool = True
    size: int = Field(170, ge=32, le=600, description="Emoji size in px (output frame)")
    duration_seconds: float = Field(1.3, ge=0.4, le=5, description="How long each emoji stays up")
    max_per_clip: int = Field(4, ge=0, le=20)
    min_gap_seconds: float = Field(4.0, ge=0, description="Minimum time between two pop-ups")
    y_offset: int = Field(190, description="Pixels above the subtitle line (subtitles.y_position)")
    font: str = Field("C:/Windows/Fonts/seguiemj.ttf", description="Color emoji font used to draw the emoji")
    triggers: dict[str, EmojiTrigger] = Field(default_factory=_default_emoji_triggers)


class EffectsConfig(_Section):
    punch_zoom: float = Field(0.12, ge=0, le=1, description="Extra zoom at the peak (0 = off)")
    punch_in_seconds: float = Field(0.10, gt=0)
    punch_hold_seconds: float = Field(0.35, ge=0)
    punch_out_seconds: float = Field(0.35, gt=0)
    intro_zoom: float = Field(0.15, ge=0, le=1, description="Zoom-out transition at the start (0 = off)")
    intro_seconds: float = Field(0.30, gt=0)
    whoosh: bool = True
    whoosh_file: Optional[str] = Field(None, description="File in assets/sfx; null = first file named *whoosh*")
    sfx_volume: float = Field(0.7, ge=0, le=4)


class RenderConfig(_Section):
    width: int = Field(1080, ge=144)
    height: int = Field(1920, ge=256)
    fps: int = Field(30, ge=10, le=60)
    layout: Literal["stacked", "crop"] = "stacked"
    stacked: StackedLayout = Field(default_factory=StackedLayout)
    crop: CropLayout = Field(default_factory=CropLayout)
    subtitles: SubtitleConfig = Field(default_factory=SubtitleConfig)
    emoji: EmojiConfig = Field(default_factory=EmojiConfig)
    effects: EffectsConfig = Field(default_factory=EffectsConfig)
    crf: int = Field(20, ge=0, le=51)
    preset: str = "veryfast"
    audio_bitrate: str = "192k"
    loudness_lufs: float = Field(-14.0, le=0)
    true_peak_db: float = Field(-1.5, le=0)
    two_pass_loudnorm: bool = Field(
        True, description="Measure, then linear gain + peak limiter (keeps loud moments loud); false = single-pass loudnorm"
    )
    workers: int = Field(2, ge=1, le=8, description="Clips rendered in parallel")


class LiveEnergyConfig(_Section):
    enabled: bool = True
    baseline_seconds: float = Field(60.0, ge=10, description="Rolling window the loudness is compared against")
    spike_z: float = Field(3.0, gt=0, description="Std devs above the baseline (2-second average) to count as a spike")
    min_jump_db: float = Field(6.0, ge=0, description="...and at least this many dB above the baseline mean")
    min_level_db: float = Field(-45.0, description="Ignore spikes quieter than this (near-silence noise)")


class LiveChatConfig(_Section):
    enabled: bool = True
    window_seconds: float = Field(10.0, ge=2, description="Messages/second is measured over this window")
    baseline_seconds: float = Field(180.0, ge=30, description="...and compared with the rate over this window")
    spike_ratio: float = Field(3.0, gt=1, description="Spike when the rate is this many times the baseline")
    min_rate: float = Field(1.0, ge=0, description="...and at least this many msgs/s (keeps tiny chats quiet)")
    delay_seconds: float = Field(4.0, ge=0, description="Chat reacts after the moment; peak = spike time minus this")


class LiveConfig(_Section):
    quality: str = Field("1080p60,1080p,720p60,720p,best", description="streamlink quality list, first available wins")
    segment_seconds: int = Field(30, ge=5, le=120)
    buffer_minutes: float = Field(10.0, ge=2, description="Rolling buffer of segments kept on disk")
    pre_seconds: float = Field(25.0, ge=0, description="Clip start = peak - pre_seconds")
    post_seconds: float = Field(10.0, ge=0, description="Clip end = peak + post_seconds")
    cooldown_seconds: float = Field(90.0, ge=0, description="Minimum time between two clips")
    warmup_seconds: float = Field(60.0, ge=0, description="No triggers until baselines have this much data")
    max_queue: int = Field(4, ge=1, description="Clips waiting to be processed; further triggers are dropped")
    beam_size: int = Field(2, ge=1, description="Whisper beam size for live clips (lower = faster)")
    energy: LiveEnergyConfig = Field(default_factory=LiveEnergyConfig)
    chat: LiveChatConfig = Field(default_factory=LiveChatConfig)
    retry_initial_seconds: float = Field(5.0, gt=0)
    retry_max_seconds: float = Field(120.0, gt=0)
    end_after_offline_minutes: float = Field(
        20.0, ge=0, description="Stop the session after the stream has been offline this long (0 = never)"
    )
    twitch_disable_ads: bool = True
    streamlink_args: list[str] = Field(default_factory=list, description="Extra streamlink CLI arguments")
    status_interval_seconds: float = Field(60.0, ge=5)


class Settings(_Section):
    log_level: str = "INFO"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    detect: DetectConfig = Field(default_factory=DetectConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)

    # Where this config came from (None = defaults). Not a YAML field.
    source: Optional[Path] = Field(None, exclude=True)


def load_config(path: Path | None = None) -> Settings:
    if path is None:
        env = os.environ.get("RICHY_CONFIG")
        path = Path(env) if env else Path("config.yaml")
        if not path.exists():
            if env:
                raise RichyError(f"RICHY_CONFIG points to a missing file: {path}")
            return Settings()
    elif not path.exists():
        raise RichyError(f"Config file not found: {path}")

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise RichyError(f"Could not parse {path}: {e}") from None
    if not isinstance(data, dict):
        raise RichyError(f"{path} must contain a YAML mapping at the top level")

    try:
        settings = Settings.model_validate(data)
    except ValidationError as e:
        raise RichyError(f"Invalid config in {path}:\n{e}") from None

    settings.source = path.resolve()
    base = path.resolve().parent
    for field in ("data_dir", "assets_dir"):
        p = getattr(settings.paths, field)
        if not p.is_absolute():
            setattr(settings.paths, field, (base / p).resolve())
    return settings
