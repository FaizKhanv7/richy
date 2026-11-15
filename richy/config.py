"""All tunables in one pydantic model, loaded from config.yaml.

Lookup order: --config PATH, then $RICHY_CONFIG, then ./config.yaml, then built-in defaults.
Relative `paths.data_dir` is resolved against the config file's folder (or the CWD if no file).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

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
    def gameplay_dir(self) -> Path:
        return self.assets_dir / "gameplay"

    @property
    def music_dir(self) -> Path:
        return self.assets_dir / "music"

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
    chat: bool = Field(
        True, description="Also download the chat replay (Twitch VODs, YouTube stream VODs) for highlight detection"
    )
    chat_workers: int = Field(8, ge=1, le=32, description="Parallel requests when downloading Twitch chat")


class ElevenLabsConfig(_Section):
    model: str = Field("scribe_v3", description="ElevenLabs speech-to-text model (scribe_v3, scribe_v2)")
    api_key_env: str = Field("ELEVENLABS_API_KEY", description="Env var holding the ElevenLabs API key")
    tag_audio_events: bool = Field(False, description="Tag (laughter) etc.; they are never shown as captions")
    keyterms: list[str] = Field(default_factory=list, description="Names/slang to spell right (adds 20% cost)")
    max_retries: int = Field(3, ge=0)
    timeout_seconds: float = Field(120.0, gt=0)


class CaptionsConfig(_Section):
    """Which engine transcribes each clip for its burned-in captions."""

    provider: Literal["elevenlabs", "whisper"] = "elevenlabs"
    fallback_to_whisper: bool = Field(
        True, description="Use local whisper (transcribe.clip_model) if ElevenLabs has no key or fails"
    )
    elevenlabs: ElevenLabsConfig = Field(default_factory=ElevenLabsConfig)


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
    """Renormalized over the signals that are available. Chat is the strongest signal when a
    replay exists (it's what makes live mode good), so it gets the biggest share."""

    llm: float = Field(0.4, ge=0)
    energy: float = Field(0.15, ge=0)
    chat: float = Field(0.45, ge=0)


class RerankConfig(_Section):
    """Second LLM pass: the strongest candidates are shown to the model side by side, with a
    minute of transcript, chat reactions and loudness around each, to pick the truly good ones
    and set clean start/end points."""

    enabled: bool = True
    candidates_factor: float = Field(2.5, ge=1, description="Rerank top_n x this many candidates")
    context_before_seconds: float = Field(40.0, ge=5, description="Transcript shown before each candidate's peak")
    context_after_seconds: float = Field(20.0, ge=5, description="...and after it")
    batch_size: int = Field(6, ge=1, le=20, description="Candidates per request (they're compared to each other)")
    weight: float = Field(0.6, ge=0, le=1, description="Final score = weight x rerank + (1 - weight) x signals")
    min_clip_seconds: float = Field(15.0, ge=5)
    max_clip_seconds: float = Field(55.0, ge=10)


class DetectConfig(_Section):
    top_n: int = Field(15, ge=1)
    clip_seconds: Optional[float] = Field(
        None, ge=5, le=180,
        description="Target clip length (overridden by --length / the dashboard). Clips land within about "
                    "+/-15% of it so they can start and end on a pause. null = let the reranker pick (15-55 s)",
    )
    pre_seconds: float = Field(25.0, ge=0, description="Clip start = peak - pre_seconds")
    post_seconds: float = Field(10.0, ge=0, description="Clip end = peak + post_seconds")
    min_score: float = Field(2.0, ge=0, le=10, description="Drop moments whose combined score (0-10) is below this")
    weights: SignalWeights = Field(default_factory=SignalWeights)
    energy_baseline_seconds: float = Field(60.0, ge=5, description="Rolling window for the loudness baseline")
    energy_spike_z: float = Field(2.0, gt=0, description="z-score above the baseline that counts as a spike")
    chat_baseline_seconds: float = Field(120.0, ge=5)
    chat_smooth_seconds: float = Field(5.0, ge=1)
    chat_spike_z: float = Field(2.0, gt=0)
    chat_delay_seconds: float = Field(
        5.0, ge=0, description="Chat reacts after the moment; the chat curve is shifted back by this much"
    )
    chat_reaction_boost: float = Field(
        2.0, ge=0, description="Extra weight for reaction messages (KEKW, LMAO, ???, W, 'clip it', ...)"
    )
    snap_to_pauses: bool = Field(True, description="Move clip start/end to the nearest pause so clips don't cut mid-sentence")
    llm: LLMConfig = Field(default_factory=LLMConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)


class StackedLayout(_Section):
    """Footage centered in the top part, blurred zoomed copy of the same footage behind everything."""

    fg_region: float = Field(2 / 3, gt=0.2, le=1, description="Max fraction of the height the footage may take")
    fg_center: float = Field(0.5, ge=0, le=1, description="Vertical center of the footage (0.5 = middle of the frame)")
    fg_zoom: float = Field(1.0, ge=1, le=3, description=">1 crops the sides to make the footage bigger")
    bg_blur: int = Field(12, ge=0, le=50)
    bg_darken: float = Field(0.15, ge=0, le=1)


class CropLayout(_Section):
    """Plain center crop to 9:16 (good for vertical-friendly footage / facecam-only)."""

    x_center: float = Field(0.5, ge=0, le=1, description="Horizontal crop center, 0 = left, 1 = right")


Style = Literal["default", "gameplay", "facecam"]
STYLES: tuple[str, ...] = ("default", "gameplay", "facecam")


class GameplayStyle(_Section):
    """style: gameplay -- the clip on top, muted background gameplay (random pick) on the bottom."""

    urls: list[str] = Field(
        default_factory=list,
        description="YouTube links of background gameplay; one is picked at random per clip and downloaded "
                    "once (video only) to assets/gameplay/. Any .mp4/.mkv/.webm you drop there is used too.",
    )
    max_height: int = Field(1080, ge=360, le=2160, description="Download quality cap for gameplay videos")
    split: float = Field(0.5, ge=0.25, le=0.75, description="Fraction of the height the clip takes (top)")
    skip_seconds: float = Field(30.0, ge=0, description="Never start the gameplay within this many seconds of either end")
    x_center: float = Field(0.5, ge=0, le=1, description="Horizontal crop center of the clip on top")
    caption_y: float = Field(0.5, gt=0, lt=1, description="Caption line in this style (0.5 = on the seam)")


class FacecamStyle(_Section):
    """style: facecam -- the streamer's webcam on top, the rest of the gameplay on the bottom."""

    region: Optional[list[float]] = Field(
        None, min_length=4, max_length=4,
        description="Webcam box [x, y, w, h] as fractions of the source frame; null = detect automatically",
    )
    split: float = Field(0.4, ge=0.2, le=0.7, description="Fraction of the height the facecam takes (top)")
    padding: float = Field(0.15, ge=0, le=1, description="Extra room around a detected cam box (fraction of its size)")
    gameplay_x_center: float = Field(0.5, ge=0, le=1, description="Horizontal crop center of the gameplay (bottom)")
    gameplay_zoom: float = Field(1.0, ge=1, le=3, description=">1 zooms into the gameplay further")
    samples: int = Field(16, ge=4, le=60, description="Frames analysed per clip to find the webcam")
    fallback: Literal["default", "gameplay"] = Field(
        "default", description="Style used when no webcam is found (e.g. full-screen camera / just-chatting)"
    )
    caption_y: float = Field(0.5, gt=0, lt=1, description="Caption line in this style (emoji pop up just above it)")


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
        "laugh": ("😂", ["lol", "lmao", "lmfao", "haha", "hahaha", "ha ha", "funny", "hilarious", "laughing",
                        "laugh", "joke", "joking", "kidding", "comedy", "bruh", "goofy", "silly", "ridiculous"]),
        "fire": ("🔥", ["fire", "insane", "lit", "sick", "goated", "cooking", "cooked", "heat", "crazy", "lets go",
                       "let's go", "go go", "huge", "massive", "best", "beast", "hard", "nuts", "wild", "hype",
                       "sheesh", "dope", "epic", "legendary", "unreal", "fast", "speed"]),
        "shock": ("😱", ["no way", "oh my god", "omg", "oh my gosh", "shocked", "scary", "scared", "terrifying",
                        "what the", "wtf", "holy", "oh no", "no no", "wow", "whoa", "woah", "jesus", "yikes",
                        "unbelievable", "impossible", "how", "bro what"]),
        "skull": ("💀", ["dead", "died", "dying", "die", "skull", "rip", "killed", "kill", "i'm done", "im done",
                        "crying", "bro", "nah", "nope", "trash", "worst", "terrible", "fail", "failed", "lost",
                        "lose", "embarrassing", "cringe"]),
        "money": ("💰", ["money", "cash", "dollars", "dollar", "rich", "paid", "pay", "million", "billion",
                        "thousand", "bucks", "expensive", "buy", "bought", "price", "free", "coins", "v bucks"]),
        "win": ("🏆", ["win", "won", "winner", "winning", "victory", "champion", "clutch", "gg", "first place",
                      "number one", "dub", "goat", "w", "beat", "trophy"]),
        "love": ("❤️", ["love", "heart", "cute", "adorable", "beautiful", "sweet", "thank you", "thanks",
                       "appreciate", "miss you", "friend", "family", "mom", "baby"]),
        "eyes": ("👀", ["sus", "suspicious", "look at", "look", "watch this", "watch", "wait what", "wait",
                       "see", "secret", "hidden", "spy", "lowkey", "peep", "check this", "new"]),
        "hundred": ("💯", ["facts", "exactly", "hundred percent", "for real", "fr", "true", "real", "literally",
                          "honestly", "definitely", "yes", "yeah yeah", "deadass", "on god", "promise"]),
        "clap": ("👏", ["congrats", "congratulations", "amazing", "perfect", "applause", "respect", "nice",
                       "good job", "well done", "proud", "incredible", "awesome", "great"]),
        "angry": ("😡", ["angry", "mad", "furious", "rage", "pissed", "hate", "annoying", "stupid", "shut up",
                        "why", "come on", "seriously", "ugh"]),
        "brain": ("🧠", ["genius", "smart", "big brain", "brain", "idea", "think", "thinking", "plan",
                        "strategy", "iq", "learn", "know"]),
        "think": ("🤔", ["hmm", "maybe", "what if", "wonder", "confused", "question", "really", "huh", "weird"]),
        "game": ("🎮", ["game", "gaming", "play", "playing", "fortnite", "minecraft", "level", "boss", "controller"]),
        "food": ("🍕", ["food", "eat", "eating", "hungry", "pizza", "burger", "chicken", "snack", "delicious"]),
    }
    return {k: EmojiTrigger(emoji=e, words=w) for k, (e, w) in t.items()}


class EmojiConfig(_Section):
    """Emoji that pop up above the captions when certain words are spoken."""

    enabled: bool = True
    size: int = Field(170, ge=32, le=600, description="Emoji size in px (output frame)")
    duration_seconds: float = Field(1.3, ge=0.4, le=5, description="How long each emoji stays up")
    max_per_clip: int = Field(6, ge=0, le=30)
    min_per_clip: int = Field(
        4, ge=0, le=30, description="If trigger words give fewer, fill in emoji on emphatic words (!, ?, CAPS, after pauses)"
    )
    min_gap_seconds: float = Field(2.5, ge=0, description="Minimum time between two pop-ups")
    y_offset: int = Field(190, description="Pixels above the subtitle line (subtitles.y_position)")
    font: str = Field("C:/Windows/Fonts/seguiemj.ttf", description="Color emoji font used to draw the emoji")
    triggers: dict[str, EmojiTrigger] = Field(default_factory=_default_emoji_triggers)


class SfxTrigger(_Section):
    words: list[str] = Field(default_factory=list, description="Words/phrases that always trigger the sound")
    emphatic_words: list[str] = Field(
        default_factory=list,
        description="Common words that only trigger when stressed (! ? . CAPS, repeated, or before a pause)",
    )
    file: Optional[str] = Field(
        None, description="Sound file in assets/sfx; null = assets/sfx/<name>.wav/.mp3/..., else the built-in sound"
    )
    volume: float = Field(1.0, ge=0, le=4, description="Relative to render.sfx.volume")
    color: Optional[str] = Field(None, description="'#RRGGBB' tint flashed over the video with the sound; null = none")


def _default_sfx_triggers() -> dict[str, "SfxTrigger"]:
    t = {
        "correct": (["facts", "exactly", "correct", "thats right", "that's right", "you're right", "youre right",
                     "for real", "hundred percent", "on god", "deadass", "true that", "nailed it", "bingo",
                     "yes sir", "big facts"],
                    ["yes", "true", "right", "real", "fr", "yep", "yup", "definitely"]),
        "wrong": (["wrong", "incorrect", "thats cap", "that's cap", "no way bro", "denied", "nope", "nah bro",
                   "absolutely not", "hell no", "not true"],
                  ["no", "nah", "false", "cap", "fail", "failed", "never"]),
        "boom": (["oh my god", "oh my gosh", "what the", "wtf", "no way", "bro what", "wait what", "are you serious",
                  "holy", "insane", "are you kidding", "what the hell", "what the heck"],
                 ["what", "bro", "dude", "omg", "wow", "whoa", "huh"]),
        "cash": (["money", "cash", "dollars", "million", "billion", "bucks", "bands", "rich", "paid", "expensive",
                  "racks", "get paid", "thousand dollars"], []),
        "airhorn": (["lets go", "let's go", "lets goo", "lets gooo", "we won", "clutch", "goated", "victory",
                     "winner", "w rizz", "sheesh", "ez"],
                    ["w", "gg", "goat", "dub"]),
    }
    colors = {"correct": "#00E05A", "cash": "#00E05A", "wrong": "#FF1E1E", "boom": "#FF1E1E", "airhorn": "#FFC400"}
    return {k: SfxTrigger(words=w, emphatic_words=e, color=colors.get(k)) for k, (w, e) in t.items()}


class SfxConfig(_Section):
    """Sound effects on trigger words, mixed in like the emoji pop-ups (see richy/sfx.py)."""

    enabled: bool = True
    volume: float = Field(0.35, ge=0, le=4, description="Sound effect level next to the (normalized) voice")
    max_per_clip: int = Field(4, ge=0, le=20)
    min_gap_seconds: float = Field(4.0, ge=0, description="Minimum time between two sound effects")
    offset_seconds: float = Field(0.0, ge=-1, le=1, description="Shift every sound (negative = earlier)")
    flash: bool = Field(True, description="Flash each sound's `color` over the video when it plays")
    flash_opacity: float = Field(0.35, ge=0.05, le=1, description="Strength of the tint at its peak")
    flash_seconds: float = Field(0.6, ge=0.15, le=3, description="How long a flash lasts (quick in, hold, fade out)")
    triggers: dict[str, SfxTrigger] = Field(default_factory=_default_sfx_triggers)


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


MOODS: tuple[str, ...] = ("calm", "funny", "hype", "rage", "tense", "wholesome")


class MusicConfig(_Section):
    """Background music per beat, by mood: assets/music/<mood>/*.mp3 (funny, hype, rage, tense,
    wholesome, calm). Use music you have the rights to (YouTube Audio Library, Epidemic, ...)."""

    enabled: bool = True
    volume: float = Field(0.22, ge=0, le=2, description="Music level next to the (normalized) voice")
    duck: bool = Field(True, description="Turn the music down while someone is talking")
    builtin: bool = Field(
        True, description="No files for a mood? Use a simple synthesized stand-in loop (false = no music then)")
    calm: bool = Field(False, description="Also put music under 'calm' beats (default: silence = contrast)")
    fade_seconds: float = Field(0.25, ge=0, le=3, description="Fade in/out at every music change")


class AdvancedEditConfig(_Section):
    """render.edit: advanced -- an editor-style cut instead of one continuous clip. An LLM (the
    detect.llm model) reads the transcript, chat and loudness around the moment and plans 2-6
    beats (setup -> escalation -> payoff -> reaction), optionally opening on a flash-forward of
    the payoff. Each beat gets a mood (music) and a framing (facecam / gameplay / split)."""

    window_before_seconds: float = Field(75.0, ge=10, le=300, description="How far before the peak the edit may reach")
    window_after_seconds: float = Field(25.0, ge=5, le=120, description="...and after it")
    min_seconds: float = Field(20.0, ge=5, le=120, description="Shortest finished edit")
    max_seconds: float = Field(50.0, ge=10, le=180, description="Longest finished edit")
    max_beats: int = Field(6, ge=1, le=12, description="Most pieces stitched together")
    cold_open: bool = Field(True, description="Allow opening on 1-3 s of the payoff, then rewinding to the setup")
    tighten_pauses: bool = Field(True, description="Cut silences longer than max_pause_seconds (jump cuts)")
    max_pause_seconds: float = Field(0.8, ge=0.3, le=5)
    switch_layouts: bool = Field(
        True, description="Switch framing per beat: facecam full-screen for reactions/crashouts, gameplay for action, "
                          "split for the rest (needs a facecam; without one, reactions get a zoom instead)")
    cam_zoom: float = Field(1.12, ge=1, le=2, description="Extra zoom on the full-screen facecam")
    crashout_hits: bool = Field(True, description="Boom + red flash + zoom punch where a rage beat starts")
    title: bool = Field(True, description="Hook title box at the top (written by the LLM)")
    title_seconds: float = Field(0.0, ge=0, description="How long the title stays up; 0 = the whole clip")
    title_y: float = Field(0.1, gt=0, lt=1, description="Vertical center of the title box")
    title_font_size: int = Field(60, ge=20, le=200)
    title_max_chars: int = Field(22, ge=8, le=60, description="Wrap the title onto a new line after about this many characters")
    music: MusicConfig = Field(default_factory=MusicConfig)


class RenderConfig(_Section):
    width: int = Field(1080, ge=144)
    height: int = Field(1920, ge=256)
    fps: int = Field(30, ge=10, le=60)
    style: Style = Field(
        "default", description="default (layout below) | gameplay (clip over random gameplay) | facecam (cam over gameplay)"
    )
    layout: Literal["stacked", "crop"] = Field("stacked", description="Layout of the default style")
    edit: Literal["simple", "advanced"] = Field(
        "simple", description="simple = one continuous clip | advanced = stitched beats, mood music, framing "
                              "switches, hook title (override per run: --edit, or the dashboard)")
    advanced: AdvancedEditConfig = Field(default_factory=AdvancedEditConfig)
    stacked: StackedLayout = Field(default_factory=StackedLayout)
    crop: CropLayout = Field(default_factory=CropLayout)
    gameplay: GameplayStyle = Field(default_factory=GameplayStyle)
    facecam: FacecamStyle = Field(default_factory=FacecamStyle)
    subtitles: SubtitleConfig = Field(default_factory=SubtitleConfig)
    emoji: EmojiConfig = Field(default_factory=EmojiConfig)
    sfx: SfxConfig = Field(default_factory=SfxConfig)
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
    reaction_boost: float = Field(
        2.0, ge=0,
        description="Reaction messages (KEKW, LUL, LMAO, ???, W, 💀...) count 1 + this; 'clip it' 1 + 2x this. "
                    "A big chat that is always busy still spikes when it switches to reacting. 0 = count every message once",
    )
    clip_requests: int = Field(
        3, ge=0, description="This many different chatters asking for a clip ('clip it', 'clip that', 'CLIPPED') "
                             "within clip_request_seconds triggers a clip by itself; 0 = off")
    clip_request_seconds: float = Field(20.0, ge=5)
    ignore_bots: bool = Field(True, description="Don't count !commands and bots (StreamElements, Nightbot, ...)")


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


Sensitivity = Literal["normal", "high", "max"]
SENSITIVITIES: tuple[str, ...] = ("normal", "high", "max")

# How each level scales the thresholds in config.yaml (so your own tuning carries over).
#   ratio  spike ratios (live chat):     1 + (ratio - 1) x f      3.0x -> 2.1x (high) -> 1.6x (max)
#   z      z-score / dB thresholds:      x f
#   rate   minimum chat rate:            x f
#   time   cooldown between live clips:  x f
#   count  top_n / live queue:           x f
#   score  detect.min_score:             x f
_SENS = {
    "high": dict(ratio=0.55, z=0.75, db=0.7, rate=0.5, time=0.5, count=2.0, score=0.5, clip_req=-1),
    "max": dict(ratio=0.3, z=0.6, db=0.5, rate=0.25, time=0.25, count=3.0, score=0.0, clip_req=-1),
}


Edit = Literal["simple", "advanced"]
EDITS: tuple[str, ...] = ("simple", "advanced")


class Settings(_Section):
    log_level: str = "INFO"
    sensitivity: Sensitivity = Field(
        "normal",
        description="How easily a moment counts as clip-worthy. normal = only clear spikes (the best moments); "
                    "high = about 2-3x as many clips; max = anything chat or the streamer reacts to "
                    "(launch streams, first impressions). Override per run: --sensitivity / the dashboard.",
    )
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    captions: CaptionsConfig = Field(default_factory=CaptionsConfig)
    detect: DetectConfig = Field(default_factory=DetectConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)

    # Where this config came from (None = defaults). Not a YAML field.
    source: Optional[Path] = Field(None, exclude=True)
    _tuned: bool = PrivateAttr(False)  # sensitivity already applied (see tuned())


def with_style(cfg: Settings, style: str | None) -> Settings:
    """A copy of `cfg` rendering in `style` (None = unchanged)."""
    if not style or style == cfg.render.style:
        return cfg
    if style not in STYLES:
        raise RichyError(f"Unknown style {style!r}; choose one of: {', '.join(STYLES)}")
    out = cfg.model_copy(deep=True)
    out.render.style = style  # type: ignore[assignment]
    out.source = cfg.source
    return out


def with_length(cfg: Settings, seconds: float | None) -> Settings:
    """A copy of `cfg` aiming for clips of `seconds` (None = unchanged): detection, and live mode's
    window (keeping its before/after-the-peak ratio)."""
    if not seconds:
        return cfg
    if not 5 <= seconds <= 180:
        raise RichyError("Clip length must be between 5 and 180 seconds")
    out = cfg.model_copy(deep=True)
    out.source = cfg.source
    out.detect.clip_seconds = float(seconds)
    lc = out.live
    total = lc.pre_seconds + lc.post_seconds or 1.0
    lc.pre_seconds, lc.post_seconds = seconds * lc.pre_seconds / total, seconds * lc.post_seconds / total
    return out


def with_sensitivity(cfg: Settings, level: str | None) -> Settings:
    """A copy of `cfg` at sensitivity `level` (None = unchanged). The thresholds are scaled where
    they're used (tuned()), so this only records the choice."""
    if not level or level == cfg.sensitivity:
        return cfg
    if level not in SENSITIVITIES:
        raise RichyError(f"Unknown sensitivity {level!r}; choose one of: {', '.join(SENSITIVITIES)}")
    if cfg._tuned:
        raise RichyError("with_sensitivity() must be applied before tuned()")
    out = cfg.model_copy(deep=True)
    out.sensitivity = level  # type: ignore[assignment]
    out.source = cfg.source
    return out


def with_edit(cfg: Settings, edit: str | None) -> Settings:
    """A copy of `cfg` with render.edit = `edit` (None = unchanged)."""
    if not edit or edit == cfg.render.edit:
        return cfg
    if edit not in EDITS:
        raise RichyError(f"Unknown edit mode {edit!r}; choose one of: {', '.join(EDITS)}")
    out = cfg.model_copy(deep=True)
    out.render.edit = edit  # type: ignore[assignment]
    out.source = cfg.source
    return out


def tuned(cfg: Settings) -> Settings:
    """The thresholds actually used: config.yaml's values scaled by `sensitivity`. Idempotent."""
    if cfg._tuned or cfg.sensitivity == "normal":
        return cfg
    f = _SENS[cfg.sensitivity]
    out = cfg.model_copy(deep=True)
    out.source = cfg.source
    out._tuned = True

    lc = out.live
    ch, en = lc.chat, lc.energy
    ch.spike_ratio = max(1.2, 1 + (ch.spike_ratio - 1) * f["ratio"])
    ch.min_rate *= f["rate"]
    if ch.clip_requests:
        ch.clip_requests = max(2, ch.clip_requests + f["clip_req"])
    en.spike_z = max(1.2, en.spike_z * f["z"])
    en.min_jump_db *= f["db"]
    lc.cooldown_seconds = max(20.0, lc.cooldown_seconds * f["time"])
    lc.max_queue = max(lc.max_queue, int(round(lc.max_queue * f["count"] * 2)))

    dc = out.detect
    dc.top_n = int(round(dc.top_n * f["count"]))
    dc.min_score *= f["score"]
    dc.energy_spike_z = max(1.0, dc.energy_spike_z * f["z"])
    dc.chat_spike_z = max(1.0, dc.chat_spike_z * f["z"])
    return out


def describe_sensitivity(cfg: Settings) -> str:
    """One line with the live thresholds in effect (for the log)."""
    t = tuned(cfg)
    lc = t.live
    return (f"sensitivity {cfg.sensitivity}: chat spike {lc.chat.spike_ratio:.1f}x usual "
            f"(min {lc.chat.min_rate:.2f} msg/s), audio z {lc.energy.spike_z:.1f} / +{lc.energy.min_jump_db:.1f} dB, "
            f"{lc.chat.clip_requests or 'no'} 'clip it' requests, cooldown {lc.cooldown_seconds:.0f}s, "
            f"queue {lc.max_queue}")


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
