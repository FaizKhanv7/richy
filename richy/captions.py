"""Caption transcription for individual clips.

Captions are what viewers read, so each clip's ~35 s of audio is transcribed separately with
the best available engine:

    elevenlabs   ElevenLabs Scribe (cloud). Key from $ELEVENLABS_API_KEY (never from config.yaml).
    whisper      local faster-whisper with transcribe.clip_model (the old behaviour; free, offline).

If ElevenLabs is selected but the key is missing or the API fails, we fall back to whisper with a
warning (when captions.fallback_to_whisper is on), so a render never dies because of captions.

The full-VOD transcript used for *finding* moments is still local whisper (transcribe.model):
it runs over hours of audio, which would be slow and expensive to send to a cloud API.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .config import CaptionsConfig, Settings
from .utils import RichyError, get_env, require_binary

log = logging.getLogger("richy.captions")

ELEVENLABS_URL = "https://api.elevenlabs.io/v1/speech-to-text"
FALLBACK_MODEL = "scribe_v2"


class CaptionError(RichyError):
    pass


def provider_name(cfg: Settings) -> str:
    """Which engine will actually run ('elevenlabs:<model>' or 'whisper:<model>'); used in cache keys."""
    cc = cfg.captions
    if cc.provider == "elevenlabs" and get_env(cc.elevenlabs.api_key_env):
        return f"elevenlabs:{cc.elevenlabs.model}"
    tc = cfg.transcribe
    return f"whisper:{tc.clip_model or tc.model}"


# --------------------------------------------------------------------------- audio

def _clip_audio_mp3(video: Path, start: float, end: float) -> bytes:
    """[start, end] of the video's audio as a small mono mp3 (~35 s -> ~300 KB)."""
    proc = subprocess.run(
        [require_binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
         "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise CaptionError(f"ffmpeg could not extract clip audio: {proc.stderr.decode(errors='replace')[-500:]}")
    return proc.stdout


# --------------------------------------------------------------------------- ElevenLabs

def _multipart(fields: dict[str, str], file_bytes: bytes, filename: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f"Content-Type: audio/mpeg\r\n\r\n".encode())
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _elevenlabs_request(cc: CaptionsConfig, key: str, audio: bytes, model: str,
                        language: str | None) -> dict[str, Any]:
    el = cc.elevenlabs
    fields = {
        "model_id": model,
        "timestamps_granularity": "word",
        "tag_audio_events": "true" if el.tag_audio_events else "false",
        "diarize": "false",
    }
    if language:
        fields["language_code"] = language
    if el.keyterms:
        fields["keyterms"] = json.dumps(el.keyterms[:1000])
    body, ctype = _multipart(fields, audio, "clip.mp3")

    last_err = ""
    for attempt in range(el.max_retries + 1):
        req = urllib.request.Request(ELEVENLABS_URL, data=body, method="POST",
                                     headers={"xi-api-key": key, "Content-Type": ctype, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=el.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            if e.code == 401:
                raise CaptionError(f"ElevenLabs rejected the API key in ${el.api_key_env}.") from None
            if e.code in (429, 500, 502, 503, 504) and attempt < el.max_retries:
                last_err = f"HTTP {e.code}: {detail}"
                time.sleep(min(2 ** attempt * 2, 30))
                continue
            raise CaptionError(f"ElevenLabs HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = str(e)
            if attempt < el.max_retries:
                time.sleep(min(2 ** attempt * 2, 30))
                continue
    raise CaptionError(f"ElevenLabs request failed after retries: {last_err}")


def _elevenlabs_words(cfg: Settings, video: Path, start: float, end: float,
                      language: str | None) -> tuple[list[dict[str, Any]], str | None]:
    cc = cfg.captions
    key = get_env(cc.elevenlabs.api_key_env)
    if not key:
        raise CaptionError(f"No ElevenLabs API key in ${cc.elevenlabs.api_key_env}.")
    a, b = max(0.0, start - 0.3), end + 0.3
    audio = _clip_audio_mp3(video, a, b)
    if len(audio) < 1000:
        return [], language
    model = cc.elevenlabs.model
    try:
        data = _elevenlabs_request(cc, key, audio, model, language)
    except CaptionError as e:
        # A newer model id might not be enabled for every account; retry once with a known one.
        if model != FALLBACK_MODEL and "model" in str(e).lower() and "HTTP 4" in str(e):
            log.warning("ElevenLabs model %r was refused; retrying with %s.", model, FALLBACK_MODEL)
            data = _elevenlabs_request(cc, key, audio, FALLBACK_MODEL, language)
        else:
            raise
    words: list[dict[str, Any]] = []
    for w in data.get("words") or []:
        if w.get("type") != "word" or w.get("start") is None or w.get("end") is None:
            continue
        text = str(w.get("text", "")).strip()
        if not text:
            continue
        lp = w.get("logprob")
        words.append({
            "word": text,
            "start": round(a + float(w["start"]), 3),
            "end": round(a + float(w["end"]), 3),
            "probability": round(min(1.0, 2.718281828 ** float(lp)), 3) if lp is not None else None,
        })
    return words, data.get("language_code") or language


# --------------------------------------------------------------------------- public API

class CaptionTranscriber:
    """Transcribes clip windows for captions. Create once and reuse (whisper loads lazily, once)."""

    def __init__(self, cfg: Settings, language: str | None = None, whisper_beam: int = 5) -> None:
        self.cfg = cfg
        self.language = language
        self.whisper_beam = whisper_beam
        self._whisper: Any = None
        self._warned = False
        cc = cfg.captions
        self.use_elevenlabs = cc.provider == "elevenlabs"
        if self.use_elevenlabs and not get_env(cc.elevenlabs.api_key_env):
            if not cc.fallback_to_whisper:
                raise CaptionError(
                    f"captions.provider is elevenlabs but ${cc.elevenlabs.api_key_env} is not set. In PowerShell: "
                    f'setx {cc.elevenlabs.api_key_env} "sk_..." and open a new terminal.')
            log.warning("$%s is not set; captions fall back to local whisper '%s'.",
                        cc.elevenlabs.api_key_env, cfg.transcribe.clip_model or cfg.transcribe.model)
            self.use_elevenlabs = False

    @property
    def name(self) -> str:
        if self.use_elevenlabs:
            return f"elevenlabs:{self.cfg.captions.elevenlabs.model}"
        tc = self.cfg.transcribe
        return f"whisper:{tc.clip_model or tc.model}"

    def load(self) -> None:
        """Load the whisper model up front if it will be used (live mode does this at startup)."""
        if not self.use_elevenlabs:
            self._get_whisper()

    def _get_whisper(self) -> Any:
        if self._whisper is None:
            from .transcribe import _load_model

            tc = self.cfg.transcribe
            self._whisper = _load_model(tc.model_copy(update={"model": tc.clip_model or tc.model}))
        return self._whisper

    def words(self, video: Path, start: float, end: float,
              reference: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Word timestamps (absolute times in the video) for [start, end].

        `reference` = the full-video transcript's words for the same window, if there is one.
        If this pass hears far less than the reference did (whisper sometimes gives up on loud
        yelling over game audio), the reference words are used instead, so a clip never ends up
        with no captions while the full transcript clearly had speech there."""
        words = self._words(video, start, end)
        ref = [w for w in reference or [] if start <= w["start"] < end]
        if len(ref) >= 8 and len(words) < 0.5 * len(ref):
            log.warning("Captions for %.0f-%.0fs only got %d word(s) vs %d in the full transcript; "
                        "using the full transcript's words for this clip.", start, end, len(words), len(ref))
            return [{k: w.get(k) for k in ("word", "start", "end", "probability")} for w in ref]
        if len(words) <= 2 and end - start > 8:
            log.warning("Captions for %.0f-%.0fs found almost no speech (%d word(s)).", start, end, len(words))
        return words

    def _words(self, video: Path, start: float, end: float) -> list[dict[str, Any]]:
        if self.use_elevenlabs:
            try:
                words, lang = _elevenlabs_words(self.cfg, video, start, end, self.language)
                if lang and not self.language:
                    self.language = lang
                return words
            except CaptionError as e:
                if not self.cfg.captions.fallback_to_whisper:
                    raise
                if not self._warned:
                    log.warning("ElevenLabs captions failed (%s); using local whisper instead.", e)
                    self._warned = True
        from .transcribe import transcribe_window

        lang = self.language
        if lang and len(lang) == 3:  # ElevenLabs may report ISO-639-3 ('eng'); whisper wants 'en'
            lang = {"eng": "en", "spa": "es", "fra": "fr", "deu": "de", "por": "pt"}.get(lang)
        return transcribe_window(self._get_whisper(), video, start, end, beam_size=self.whisper_beam, language=lang)
