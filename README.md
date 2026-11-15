# richy

Turn long videos and live streams into short vertical (9:16) clips with burned-in animated
subtitles. Everything runs on CPU.

```powershell
clipper run "https://www.twitch.tv/videos/123456789" --top 10
```

This runs ingest → transcribe → detect → render and prints a table of the clips it made. For
live streams:

```powershell
clipper live "https://www.twitch.tv/somechannel"
```

This records the stream and makes a clip whenever chat or the audio spikes.

Two switches change what you get, on every command and in the dashboard:

```powershell
clipper live "https://www.twitch.tv/somechannel" --sensitivity max   # clip every reaction (launch day)
clipper run "<url>" --edit advanced     # stitched beats, mood music, facecam switches, hook title
```

## Layout

```
richy/
  ingest.py      download VODs
  live.py        record live streams, watch chat + audio, clip spikes as they happen
  transcribe.py  word-level transcripts (faster-whisper, resumable)
  chat.py        download chat replays for VODs (Twitch, YouTube streams)
  detect.py      rank highlight moments (chat + audio energy + Groq LLM, then an LLM rerank)
  captions.py    per-clip caption transcription (ElevenLabs Scribe, whisper fallback)
  trim.py        cut the head/tail or middle sections out of a rendered clip
  render.py      cut, reframe to 9:16, animated subtitles, zoom/whoosh, loudness
  pipeline.py    wires the stages together
  dashboard.py   local review UI (FastAPI) + dashboard.html (single page, no build step)
  config.py      every tunable, in one pydantic model loaded from config.yaml
  cli.py         typer CLI (`clipper`, also installed as `richy`)
  utils.py       logging, ffmpeg/ffprobe helpers, atomic JSON writes
assets/
  sfx/           whoosh.wav (generated placeholder; replace with your own)
  fonts/         optional .ttf/.otf files for subtitles
data/
  raw/           <id>.mp4, <id>.json (metadata), optional <id>.chat.json
  transcripts/   <id>.json, <id>_moments.json, <id>.work/ and <id>.detect/ (caches)
  clips/         <id>_<n>.mp4 (+ <id>_<n>.json sidecars, <id>_clips.json manifest)
  clips/live/    clips made by `clipper live`
  live/<session>/  rolling buffer, chat/signal/trigger logs, per-trigger snippets
  approved/      clips you approved in the dashboard
  rejected/      clips you rejected (kept, not deleted)
config.yaml
```

Each stage reads and writes files in `data/`, keyed by `video_id`, so you can rerun any stage
on its own. A stage skips work whose output already exists; pass `--force` to redo it.

## Install on Windows 11

### 1. Python 3.11

```powershell
winget install -e --id Python.Python.3.11
```

Or use the installer from python.org and tick **"Add python.exe to PATH"**. Open a **new**
terminal afterwards and check:

```powershell
py -3.11 --version
```

### 2. ffmpeg

The easiest option is winget, which installs the gyan.dev build and adds it to PATH:

```powershell
winget install -e --id Gyan.FFmpeg
```

Alternatives:
- **Scoop:** `scoop install ffmpeg`
- **Chocolatey** (admin shell): `choco install ffmpeg`
- **Manual:** download `ffmpeg-release-essentials.zip` from https://www.gyan.dev/ffmpeg/builds/,
  extract it to e.g. `C:\ffmpeg`, then add `C:\ffmpeg\bin` to your user PATH: Start → "Edit
  environment variables for your account" → `Path` → Edit → New → `C:\ffmpeg\bin` → OK.

**Check that it's on PATH.** Close and reopen your terminal first; PATH changes only reach
new terminals (in VS Code, restart VS Code itself).

```powershell
ffmpeg -version
ffprobe -version
where.exe ffmpeg
```

All three should print something. If `where.exe` finds nothing, the `bin` folder isn't on PATH.

### 3. Deno (needed for YouTube)

Current yt-dlp runs a small JavaScript solver to unlock YouTube's formats, and it needs
[Deno](https://deno.com) for that. Without Deno you'll see a "No supported JavaScript runtime"
warning and may only get low-resolution formats.

```powershell
winget install -e --id DenoLand.Deno
deno --version
```

If winget says **"Failed in attempting to update the source: winget"**, use one of these
instead:

```powershell
scoop install deno                      # if you have Scoop
irm https://deno.land/install.ps1 | iex # Deno's official installer
```

To repair winget itself, run `winget source reset --force` in an **administrator** terminal,
then `winget source update`.

### 4. richy

From the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
clipper doctor
```

If `Activate.ps1` is blocked ("running scripts is disabled on this system"), allow local
scripts for your user once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 5. Groq API key (for highlight detection)

Create a key at https://console.groq.com/keys. Then either set it for the current terminal
only:

```powershell
$env:GROQ_API_KEY = "gsk_..."
```

or save it permanently (takes effect in **new** terminals):

```powershell
setx GROQ_API_KEY "gsk_..."
```

The key is read only from the environment, never from `config.yaml`, so it can't end up in a
commit. To run detection without an LLM (audio energy and chat only), set
`detect.llm.enabled: false`.

### 6. ElevenLabs API key (for captions)

Captions are transcribed with ElevenLabs Scribe. Create a key at
https://elevenlabs.io/app/settings/api-keys (it needs speech-to-text access), then:

```powershell
setx ELEVENLABS_API_KEY "sk_..."
```

Open a new terminal afterwards. Like the Groq key, it's only read from the environment. Without
it, captions fall back to local whisper (`transcribe.clip_model`) and print a warning; set
`captions.provider: whisper` to use whisper on purpose. Each clip sends only its ~35 s of
audio, so a 15-clip run costs about 9 minutes of transcription.

### Check everything

`clipper doctor` checks Python, ffmpeg/ffprobe, Deno, the Python packages, the Groq key, the
sfx folder and the config. Every line should say `OK`.

The first `transcribe` downloads the whisper `small` model (~460 MB) into
`%USERPROFILE%\.cache\huggingface`. Set `transcribe.model_dir` to put it somewhere else.

## Usage

```powershell
clipper ingest "https://www.youtube.com/watch?v=VIDEO_ID"
clipper ingest "https://www.twitch.tv/videos/123456789"
clipper transcribe VIDEO_ID          # the id ingest printed, e.g. v123456789 for Twitch
clipper detect VIDEO_ID --top 15     # rank moments, print them
clipper render VIDEO_ID --workers 2  # render every moment to data/clips/

clipper run "<url>" --top 10              # all four stages, then a summary table
clipper run "<url>" --top 10 --dry-run    # stop after detect and print the moments

clipper clip "<url>" 1:23:45 1:24:20      # clip an exact range yourself (captions included)

clipper dashboard                         # review clips in the browser (http://localhost:8765)

clipper run "<url>" --length 60           # aim for ~60 s clips (default: 15-55 s, picked per clip)
clipper run "<url>" --style gameplay      # clip on top, random muted gameplay below
clipper run "<url>" --style facecam       # streamer's webcam on top, the gameplay below

clipper run "<url>" --sensitivity high    # 2-3x more clips (normal | high | max)
clipper run "<url>" --edit advanced       # editor-style cuts instead of one continuous clip
```

### Sensitivity (how many clips)

`sensitivity` in `config.yaml` (or `--sensitivity` / the dashboard's Sensitivity box) sets how
easily a moment counts as clip-worthy. It scales the thresholds you have in `config.yaml`, so
your own tuning carries over:

| | live chat spike | live audio spike | live cooldown | VOD |
|---|---|---|---|---|
| `normal` | 3.0x usual | z 3.0, +6 dB | 90 s | top 15, min score 2 |
| `high` | 2.1x | z 2.25, +4.2 dB | 45 s | top 30, min score 1, reranker more inclusive |
| `max` | 1.6x | z 1.8, +3 dB | 22 s | top 45, no minimum, reranker keeps first impressions, reveals, any real reaction |

Replaying four recorded sessions gave 0-2 clips per 10 minutes on `normal`, 2-6 on `high`
and 7-10 on `max`. Use `max` for launch streams (a new game, first impressions), where you want
the streamer opening the game for the first time even though nothing "spikes". And for anything
it still misses, press **Clip now** in the dashboard (or **C** in the live terminal).

### clip (pick the timestamps yourself)

When detection starts a clip too early or misses the good part, give the exact range:

```powershell
clipper clip "https://www.twitch.tv/videos/123456789" 1:23:45 1:24:20 --title "He actually did it"
clipper clip VIDEO_ID 5025 5060           # a video that's already in data/raw/
```

Times can be `1:23:45`, `83:45`, `5025` (seconds) or `1h23m45s`. If the full video isn't
downloaded yet, only that part (plus 3 s of padding) is downloaded to `data/raw/sections/`, so
clipping 30 s of a 6-hour stream takes seconds. The clip is captioned and rendered like any
other (no zoom punch, since you chose the framing), saved as `data/clips/<id>_900.mp4` (901,
902, ... for more), and shows up in the dashboard. The dashboard also has **From / To** boxes
under the link box with a **Clip this part** button.

`run` skips any stage whose output already exists and is up to date. Detect also checks that
its settings haven't changed, and render checks each clip's sidecar. So after tweaking
subtitle colors, `clipper run <url>` re-renders the clips without downloading, transcribing or
calling the LLM again. `--force` redoes everything.

Global options go before the command: `clipper -v -c path\to\config.yaml transcribe VIDEO_ID`.

### ingest

- Downloads the best video up to `ingest.max_height` (1080) plus the best audio, and merges them
  with ffmpeg into `data/raw/<video_id>.mp4`. When two formats have the same resolution it
  prefers H.264/AAC, because H.264 is much cheaper to decode on a CPU than VP9/AV1. Set
  `prefer_h264: false` to drop that preference.
- Writes `data/raw/<video_id>.json` with `title`, `channel`, `duration`, `url`, plus
  resolution, fps, codecs and upload date.
- If you interrupt a download, rerunning the command resumes the partial download.
- Private, removed, members-only, age-restricted, geo-blocked and upcoming videos fail with a
  short explanation instead of a traceback. If you have access with your own account, set
  `ingest.cookies_from_browser: firefox`. Chrome's cookie store is often locked on Windows
  while Chrome is open, so Firefox is more reliable. You can also export a `cookies.txt` and
  set `ingest.cookies_file`.
- Live streams are rejected here; use `clipper live` for those.
- **Chat replay:** for Twitch VODs and YouTube stream VODs, the chat replay is downloaded too
  (`data/raw/<video_id>.chat.json`). Chat is the strongest highlight signal, and it's what makes
  live mode good. Twitch chat comes from Twitch's public web API in parallel ranges
  (`ingest.chat_workers`). YouTube chat only exists for videos that were streams or premieres;
  normal uploads have none. Rerunning `clipper run` on an already-downloaded VOD fetches the
  chat if it's missing. Set `ingest.chat: false` to skip it.

### transcribe

- Extracts 16 kHz mono wav with ffmpeg, then runs faster-whisper (`int8`, CPU, **batched**,
  beam 1) with word timestamps. Batched decoding splits the audio into speech segments and
  decodes 8 at a time, which uses all your cores instead of a few.
- **Draft + refine (default):** the full video is transcribed with the fast `base` model. That
  text is only used to *find* moments, and small mistakes don't matter there. At render time,
  each clip's ~35 s is re-transcribed for its captions with **ElevenLabs Scribe**
  (`captions.provider: elevenlabs`, model `scribe_v3`), or with local whisper `small` at beam 5
  (`transcribe.clip_model`) if there's no ElevenLabs key. Live clips use the same engine.
  Caption transcripts are cached in `data/transcripts/<id>.clips/`. Add names or slang that
  keep getting misspelled to `captions.elevenlabs.keyterms`.
- Long videos are processed in ~10-minute chunks. Each cut is moved to the quietest moment
  within ±15 s so it doesn't land mid-word. Each chunk also gets 1 s of extra audio on each
  side for context. A word belongs to the chunk where it starts, so there are no duplicates.
- **Resumable:** every finished chunk is saved to `data/transcripts/<id>.work/chunk_NNNN.json`.
  After a crash or Ctrl+C, rerun the same command and finished chunks are skipped. If you change
  transcription settings in between, the old chunks are thrown away, because mixing chunks
  made with different settings would give an inconsistent transcript.
- The language is detected on the first chunk and then kept for the rest. If detection goes
  wrong (for example a long music intro), set `transcribe.language: en`.

Output `data/transcripts/<video_id>.json`:

```json
{
  "video_id": "...", "model": "small", "language": "en", "duration": 3612.4,
  "segments": [
    {"start": 1.02, "end": 4.8, "text": "Hey everyone, welcome back",
     "words": [{"word": "Hey", "start": 1.02, "end": 1.3, "probability": 0.97}, ...]}
  ],
  "words": [ ...the same words as one flat list... ]
}
```

**Speed** (measured on a Ryzen 7 with 16 threads, for a 35-minute YouTube VOD, download not
included):

| setup | transcribe | total `clipper run --top 3` |
|-------|-----------|------------------------------|
| original (`small`, beam 5, sequential) | ~14 min | ~19 min |
| `small`, batched, beam 1 | 4.5 min | ~6 min |
| **default**: `base` draft, batched + `small` refine per clip | 1.7 min | **~3 min** |

On a 10-minute excerpt, transcription speed vs. real time was 2.5× (original), 9× (`small`
batched beam 1) and 25× (`base` batched beam 1). Rough estimate for a **4-hour stream**:
~11 min transcription plus ~15 min of LLM scoring (Groq free tier, mostly running in
parallel), then about 3–4 min to refine and render 15 clips, so **roughly 20 minutes** instead
of 2 hours or more. On the free tier the LLM's token limit is the bottleneck for long streams;
a Groq paid tier removes it.

### detect

Each signal becomes a per-second score from 0 to 1:

1. **Audio energy**: RMS loudness per second (dB), compared with a rolling 60 s baseline. A
   spike is a second that is `energy_spike_z` standard deviations above what's around it. So a
   loud video doesn't score high everywhere; only sudden jumps (yelling, explosions, laughter)
   count. The result is cached in `<id>.detect/energy.json`.
2. **Transcript (LLM)**: back-to-back 30 s windows, sent 20 at a time to Groq
   (`openai/gpt-oss-120b`, low reasoning effort, strict JSON output). The model scores each
   window 0–10 for funny / shocking / hype, names the peak second, and gives a one-line reason.
   Windows with fewer than 6 words are scored 0 without a request. Every result is cached in
   `<id>.detect/llm_cache.json` after each batch, so reruns and tuning are free, and an
   interrupted run resumes. A 3-hour VOD is about 360 windows in 18 requests. Windows don't overlap, because each request
   already contains the neighbouring windows for context, and overlap doubled the token cost.
   Groq's free tier allows about 8,000 tokens per minute, so on its own this would take
   roughly 1 minute per 10 minutes of video. Two things hide that: richy paces requests using
   Groq's rate-limit headers instead of running into errors, and `clipper run` scores each
   transcript chunk **while the next one is still transcribing** (the LLM part is network-bound,
   transcription is CPU-bound). By the time detect starts, almost every window is already cached.
3. **Chat** (when a chat replay exists; ingest downloads it): messages per second, where
   *reaction* messages count extra (KEKW/LUL/LMAO, 💀, `???`, W/L, all caps; "clip it" counts
   the most; `chat_reaction_boost`). The curve is shifted back by `chat_delay_seconds` (5 s),
   because chat reacts after the moment happens, then z-scored like energy. Format:
   `[{"timestamp": 123.4, "user": "...", "message": "LUL"}, ...]` with timestamps in **seconds
   from the start of the video**.

The combined score is a weighted average (`detect.weights`: chat 0.45, LLM 0.4, energy 0.15,
renormalized over the signals that are available). Peaks are picked from the top down, and a
candidate whose clip would overlap an already-picked clip is merged into it.

4. **Rerank** (`detect.rerank`): the per-window scores above are absolute and only see 30 s of
   text, so the top ~2.5 × `top_n` candidates get a second LLM pass. The model sees each
   candidate side by side with a minute of transcript, what chat was typing (bucketed every
   5 s) and loudness spikes. It judges whether the moment works as a standalone short, and it
   picks a clean start (before the setup) and end (right after the payoff), aiming for
   20–40 s. Final score = 0.6 × rerank + 0.4 × signals. Results are cached in
   `<id>.detect/rerank_cache.json`.
5. **Clean edges** (`snap_to_pauses`): start and end are moved to the nearest pause in speech
   (±2.5 s), so clips don't start or end mid-sentence.

Moments below `min_score` (0–10) are dropped. Output goes to
`data/transcripts/<id>_moments.json`:

```json
{"rank": 1, "start": 1609.4, "end": 1641.2, "peak": 1637.0, "score": 7.4,
 "signal_score": 6.8, "rerank": 8, "title": "He fell for it AGAIN",
 "signals": {"llm": 9.0, "energy": 6.1, "chat": 8.2}, "category": "funny",
 "reason": "Streamer falls for the same trap twice; audio spike +11.3 dB over baseline; chat 5.2x usual rate",
 "text": "...transcript of the clip..."}
```

The per-second curves are saved to `<id>.detect/signals.json` if you want to plot them while
tuning weights.

### render

For each moment, one ffmpeg pass produces `data/clips/<id>_<n>.mp4`:

1. **Frame-accurate cut**: input seek plus re-encode (libx264, `crf 20`, `veryfast`).
2. **Reframe to 1080×1920**: the **style** (`render.style`, `--style`, or the dashboard's
   Style picker; see [Styles](#styles)) picks the overall look. The `default` style uses `render.layout`:
   - `stacked` (default): the footage, full width, vertically centered in the frame (`stacked.fg_center: 0.5`; lower it to move the footage up), on top of a
     blurred, darkened, zoomed copy of itself. `fg_zoom > 1` crops the sides to make the
     footage bigger.
   - `crop`: a plain 9:16 center crop (`crop.x_center` shifts it).
   To add a layout, write a function in `render.py` and register it in `LAYOUTS`.
3. **Subtitles**: an ASS file built from the word timestamps. Up to 3 words at a time, bold
   uppercase Arial Black, the current word in yellow, a small pop when each group appears,
   lower-middle of the frame. Burned in with ffmpeg's `ass` filter. Any installed font works,
   or drop a `.ttf` into `assets/fonts` and set `subtitles.font` to its family name.
4. **Emoji pop-ups**: when a trigger word is spoken ("lol" → 😂, "insane" → 🔥, "oh my god" →
   😱, "dead" → 💀, …), an emoji pops up just above the captions with a small overshoot and
   tilt, bobs for 1.3 s, then shrinks away. Up to 6 per clip, at least 2.5 s apart. The
   built-in list has ~15 sets and 250+ words and phrases. If a clip still gets fewer than 4
   (`min_per_clip`), more are added on emphatic words (ending in `!` or `?`, ALL CAPS, or right
   after a pause) using emoji that fit the clip's category (😂💀 for funny, 🔥🏆 for hype, ...).
   Adding `render.emoji.triggers` to `config.yaml` replaces the built-in list. The emoji are drawn from
   Windows' color emoji font (Segoe UI Emoji), or you can use your own image for a set by
   dropping `assets/emoji/<name>.png` (e.g. `laugh.png`, transparent background). Each
   animation is generated once into `assets/emoji/.cache/`, so it adds only about a second to
   each render. Turn it off with `render.emoji.enabled: false`.
5. **Sound effects**: like the emoji, but audio. Trigger words get a sound mixed in right on
   the word: "facts" / "that's right" → a "correct" ding, "wrong" / "nope" → a buzzer,
   "oh my god" / "no way" → a deep boom, "money" / "million" → cha-ching, "let's go" /
   "clutch" → an air horn. Very common words ("no", "yes", "what", "bro", "W") only count when
   they're stressed: ending in `!`, `?` or `.`, in CAPS, repeated ("no no no"), or followed by
   a pause. Otherwise every sentence would get a buzzer. Up to 4 per clip, at least 4 s apart,
   never over the intro whoosh. Each one also flashes a see-through tint over the video
   (green for correct / cash, red for wrong / boom, gold for the air horn): it snaps in, holds
   for a moment and fades out over 0.6 s, under the captions and emoji so they stay readable.
   Change a set's `color`, or `flash_opacity` / `flash_seconds`, or turn it off with
   `render.sfx.flash: false`. The sounds are mixed in after the voice is normalized (so they don't
   change its level) and go through the final peak limiter.
   The built-in sounds are synthesized stand-ins (made once into `assets/sfx/.builtin/`). For
   the real meme sounds, drop your own file named after the set into `assets/sfx/`
   (`correct.mp3`, `wrong.wav`, `boom.mp3`, `cash.wav`, `airhorn.mp3`) and it's used instead.
   Add your own sets, words and files under `render.sfx.triggers`, change the level with
   `render.sfx.volume`, or turn it off with `render.sfx.enabled: false`.
6. **Effects**: a 0.3 s zoom-out transition at the start with the whoosh from `assets/sfx`,
   and a quick zoom punch (+12 %) at the peak. The bundled `whoosh.wav` is a synthesized
   placeholder; replace it with your own. Any file with "whoosh" in its name is picked up.
7. **Loudness**: measure, apply one linear gain to reach -14 LUFS, then a peak limiter at -1.5 dB.
   Loud moments stay louder than the talking around them. (A plain two-pass `loudnorm` falls
   back to dynamic compression whenever a linear gain would clip, which flattens exactly the
   scream or explosion that made the moment worth clipping.)

#### Styles

| style | top | bottom |
|---|---|---|
| `default` | the `render.layout` above (stacked / crop) | |
| `gameplay` | the clip, cropped to fill (`gameplay.split`, half the frame by default) | random background gameplay, muted |
| `facecam` | the streamer's webcam (`facecam.split`, 40 % by default) | the rest of the stream's gameplay |

In both split styles the captions (and emoji) move to the seam between the two halves
(`caption_y`), and the zoom effects only apply to the top half.

**gameplay**: put YouTube links under `render.gameplay.urls`. Each clip gets one at random,
starting at a random point (never in the first or last 30 s), with its audio dropped. Each
video is downloaded once, video only, to `assets/gameplay/` (`clipper gameplay` downloads them
all up front; the first render otherwise does it). Any `.mp4`/`.mkv`/`.webm` you drop in that
folder is in the pool too. The pick is seeded by the clip, so regenerating a clip keeps the
same background.

**facecam**: richy samples 16 frames of the clip and runs OpenCV's face detector on them. The
face that stays in the same spot in most frames is the webcam: faces in the game, in a video
the streamer is watching, or in a co-streamer's smaller cam move around or show up less, so
they lose. Around that face it looks for the cam overlay's border (a straight edge that never
moves), then crops the top panel from inside it, framed on the face. If the streamer looks away
during the clip, it checks the two minutes around it too. When there's no separate cam (a
full-screen camera, IRL / just-chatting, or nobody in the cam), the clip falls back to
`facecam.fallback` (`default`) and the dashboard shows "facecam → default (no cam found)".

To check what it finds, or to pin the cam's position for a streamer whose layout confuses it:

```powershell
clipper facecam VIDEO_ID 1:02:30     # prints the box + saves a preview PNG with it drawn on
```

then copy the printed `region: [x, y, w, h]` into `render.facecam` in `config.yaml`
(remove it again before clipping a different streamer).

#### Advanced edits

`--edit advanced` (or `render.edit: advanced`, or Edit → Advanced in the dashboard) cuts each
moment like an editor instead of one continuous clip:

- **Beats.** The LLM (`detect.llm`) reads the transcript, chat and loudness of a wider stretch
  (75 s before the peak, 25 s after) and plans 2-6 beats: setup → build → payoff → reaction. It
  can open on a 1-3 s flash-forward of the payoff, then rewind (`cold_open`).
- **Jump cuts.** Silences inside a beat are cut out. A long pause with gameplay noise in it keeps
  only its last 2 s, which is what the streamer is about to react to.
- **Framing per beat.** `cam` = the facecam big (reactions, crashouts), `game` = the gameplay
  (your `render.layout`), `split` = cam over gameplay. Without a facecam, reaction beats get a
  zoom punch instead; with a full-screen camera (IRL / just chatting), cam beats are a close crop.
- **Music per mood.** Each beat has a mood: calm (no music), funny, hype, rage, tense, wholesome.
  Drop tracks into `assets\music\<mood>\` (phonk for rage, trap for hype, goofy for funny...).
  A random one is picked per clip and ducked under speech. Until you add some, simple
  synthesized stand-in loops are used (`music.builtin: false` turns them off). Only use music
  you have the rights to.
- **Crashouts.** Where a rage beat starts: a boom, a red flash and a zoom punch.
- **Hook title.** A white box at the top with a title the LLM writes ("He Said It Was Impossible").

Captions, emoji and word sound effects work as usual on the stitched timeline. The plan is
saved to `data/clips/.plans/<id>_<n>.json`, and the clip's `.json` lists the beats, framings and
music used. Live mode records the wider window for each clip when the session runs with
`--edit advanced`, so clips arrive ~15 s later. Without a Groq key, a simple plan is used
(setup, then the peak in a reaction framing).

Clips render in parallel (`render.workers`, default 2; `--workers` overrides it), and each
ffmpeg gets an equal share of the CPU threads. On a Ryzen 7, a 35 s clip takes roughly
10–30 s depending on the source resolution. A clip is skipped when its `.mp4` and sidecar
`.json` match the current moment and render settings.

### live

```powershell
clipper live "https://www.twitch.tv/somechannel"
clipper live "https://www.youtube.com/@SomeChannel/live"
clipper live "https://www.twitch.tv/somechannel" --dry-run   # only log triggers (for tuning)
clipper live "https://www.twitch.tv/somechannel" --no-chat   # audio spikes only
```

Leave `clipper dashboard` open in another terminal, and clips show up there (marked LIVE) as
they're made. Stop with **Ctrl+C**: recording stops right away, clips already queued are
finished, and a second Ctrl+C aborts. If the stream is offline, richy keeps retrying with
backoff and ends the session after `end_after_offline_minutes` (default 20).

How it works, and why it keeps up on a CPU:

- **Recording** is `streamlink | ffmpeg` with stream copy (no re-encoding, so almost no CPU),
  cut into 30-second `.ts` segments in `data/live/<session>/segments/`. Only the last 10
  minutes are kept. The same ffmpeg also writes a tiny 8 kHz audio feed for the loudness
  monitor.
- **Chat**: Twitch over anonymous, read-only IRC (no account or token needed); YouTube through
  pytchat. For YouTube use the channel's `/live` URL; it is resolved to the current broadcast
  on every reconnect.
- **Triggers**: every second, richy compares chat activity over the last 10 s with the 3
  minutes before, and the 2 s loudness with the last minute. Chat activity is reaction-weighted:
  KEKW / LUL / LMAO / ??? / W / 💀 count 3x and "clip it" 5x, so a huge chat that's always busy
  still spikes when everyone starts reacting. Bots and !commands aren't counted. Separately,
  three different chatters asking for a clip within 20 s is a trigger of its own
  (`live.chat.clip_requests`). A spike past the threshold fires once, on the rising edge. Within
  the cooldown (90 s) further spikes are logged but not clipped. If two signals fire for the
  same moment, they're merged into one clip that scores higher. How easily all this fires is the
  `sensitivity` (see above).
- **Clip it yourself**: press **C** in the live terminal, or **Clip now** on the job in the
  dashboard, and the last ~30 s become a clip right away (no cooldown, no queue limit).
- **Clipping**: as soon as the buffer holds `[peak - 25 s, peak + 10 s]` (up to one segment
  later), those segments are copied into `triggers/<n>/source.ts`, which takes no time. One
  background worker then transcribes only that ~35 s piece (the Whisper model stays loaded, beam
  size 2) and renders it with the normal render settings. On a Ryzen 7 that's about 5–10 s of
  transcription plus 10–15 s of rendering, so a clip is ready **~40–60 s after the moment**.
  The worker handles one clip at a time and never slows down recording or chat. If triggers
  arrive faster than clips can render, at most `max_queue` wait and the rest are dropped and
  logged.
- **Reconnects**: if the stream drops, goes offline or the connection fails, both recorder and
  chat retry with exponential backoff (5 s → 10 s → … → 2 min). A new recording run starts new
  segments, and clips never span two runs. After a chat reconnect the chat baseline starts over.
- **Sleep**: while a session records, richy asks Windows not to go to sleep (closing a laptop lid
  can still do it, depending on your power settings). If the PC sleeps or the stream stalls
  anyway, the recording's clock is re-synced to the chat's, and the baselines restart, so clips
  after that still cut the right moment.

**Tuning thresholds.** Every session writes logs to `data/live/<session>/`:

| file | contents |
|------|----------|
| `triggers.jsonl` | every spike: the chat and audio values that caused it, and the outcome (`clip_3`, `cooldown`, `merged_into_clip_2`, `dropped_queue_full`, `ignored_warmup`) |
| `signals.jsonl` | chat rate/baseline and loudness/baseline/z for **every second** |
| `chat.jsonl` | every chat message with its session time |
| `clips.jsonl` | each finished clip with lag and transcribe/render timings |

You can also replay a recording as if it were live, which is great for tuning without waiting
for a real stream:

```powershell
clipper live D:\recordings\stream.mp4 --speed 4
```

If `stream.chat.json` sits next to the video (the same format as `detect` uses), its chat is
replayed in sync.

### dashboard

```powershell
clipper dashboard              # opens http://localhost:8765
clipper dashboard --port 9000 --no-open
```

**Start work from the page.** Paste a YouTube or Twitch link into the box at the top:

- **Make clips (VOD)** runs `clipper run <link> --top N` in the background.
- **Go live** runs `clipper live <link>`.
- **Sensitivity** and **Edit** apply to what you start (empty = `config.yaml`), and the page
  remembers your choice.
- A running live job has a **Clip now** button: it clips the last ~30 s, whatever chat is doing.

Each job shows its status and latest log line; expand "log" for more (full logs are in
`data/jobs/`). **Stop** on a live job works like Ctrl+C: recording stops and queued clips
finish. Click again to force-stop. Stopping a VOD job ends it, and running the same link again
resumes where it left off. Closing the dashboard stops its jobs the same way.

**Three tabs:**

| tab | folder | buttons |
|-----|--------|---------|
| To review | `data/clips/` and `data/clips/live/` | **Approve**, **Reject**, **Regenerate**, **Trim**, **Download** |
| Approved | `data/approved/` | **Show in folder**, **Back to review**, **Trim**, **Download** |
| Rejected | `data/rejected/` | **Show in folder**, **Back to review**, **Trim**, **Download** |

**Trim** opens an editor. Drag the white handles to cut the start or end. To remove a part in
the middle, play to where it starts, press **Cut from here…** (or `C`), play to where it ends
and press it again. `[` and `]` set the start and end at the playhead. The preview skips
removed parts so you can watch the result before saving. Saving re-encodes the clip in a few
seconds. The untouched render is kept in `data/originals/`, so you can reopen Trim to change
the cut, and **Reset** + Save puts the full clip back. Regenerate keeps your trim.
**Download** saves the clip (trimmed, if you trimmed it) through the browser.

Approve and Reject **move** the clip's `.mp4` and `.json` into those folders. Nothing is ever
deleted, and a message shows where the clip went. **Back to review** puts it back where it
came from. **Regenerate** re-renders the clip from its original moment using the current
`config.yaml`, reloaded on every click, so you can tweak subtitle colors or `fg_zoom`, click
Regenerate and compare. Only one clip regenerates at a time. **Re-render as** switches a clip's
style and its edit (Simple / Advanced). A live clip made in simple mode only has its ~35 s
snippet to work with, so an advanced re-render of it has less material to cut.

The page refreshes every 10 seconds (every 3 while something is running), so clips appear as
they finish. It listens only on `127.0.0.1` and has no login, so don't expose it to your
network.

## Configuration

All tunables live in `config.yaml` (see the comments in the file). richy looks for a config
in this order: `--config PATH`, then `%RICHY_CONFIG%`, then `.\config.yaml`, then built-in
defaults. Unknown keys are rejected, so a typo fails loudly. A relative `paths.data_dir` is
resolved from the config file's folder.

## Troubleshooting

- **`'ffmpeg' was not found on PATH`**: see step 2, and open a new terminal.
- **`Could not load whisper model` / DLL load failed**: install the latest
  [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe).
- **YouTube "Sign in to confirm you're not a bot" / HTTP 403**: run `pip install -U yt-dlp`.
  YouTube changes often and yt-dlp updates to keep up.
- **`Only N moment(s) scored at least detect.min_score`**: the video has few strong moments.
  Use `--sensitivity high` (or `max`), lower `detect.min_score`, or look at
  `<id>.detect/signals.json` to see what each signal found.
- **Groq rate limit (429)**: the free tier has per-minute token limits. richy retries with
  backoff and caches every finished batch, so just rerun. Lowering `detect.llm.concurrency` to
  1 also helps.
- **Live: too many / too few clips**: try `--sensitivity high` / `max` (or back to `normal`).
  For finer control, look at `triggers.jsonl` and `signals.jsonl` for that session, then adjust `live.energy.spike_z` / `min_jump_db` or `live.chat.spike_ratio` /
  `min_rate`. Replay a saved stream with `--speed 4 --dry-run` to try new values quickly.
- **Live: `Stream not available (offline)`**: the channel isn't live. richy keeps retrying
  until `end_after_offline_minutes`.
- **Subtitles in the wrong font**: the font family name in `subtitles.font` must match exactly
  what Windows shows in Settings → Fonts.
