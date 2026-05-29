# ClipForge — Agentic Video Highlight Generator

Input a video file or YouTube URL → get back vertical TikTok-ready clips of the most shareable "buzz" / MVP moments. ClipForge doesn't just *cut* clips, it **builds** them: an LLM "editor" stitches a setup to its payoff (e.g. a debate question → where the answer lands), drops the dead air in between, and writes a copy-paste caption + hashtags for each clip. **Auto-cut**: no fixed clip count — it keeps however many moments clear the buzz threshold (you tune the sensitivity, not a number).

## Architecture

A LangGraph state machine orchestrates 8 agents. LLM calls go through **LiteLLM**, so you can swap between **Ollama Cloud** (default: `gpt-oss:120b`), OpenAI, Anthropic, Groq, etc. by changing one env var.

```
   FastAPI UI ──POST /jobs──▶ LangGraph DAG

   ingest ─▶ shot_detect ─▶ transcribe ─▶ audio ─▶ score ─▶ select ─▶ compose ─▶ render
  (yt-dlp)  (PySceneDet)   (f-whisper)  (librosa) (virality (thresh-  (LLM edit  (ffmpeg
                            +words)      RMS)     +audio)   old+NMS)  +caption)  concat+ASS)
```

- **score** fuses an LLM "virality" rubric (0–100) with the **audio-energy** "buzz" signal.
- **select** keeps everything above a sensitivity-driven threshold and suppresses overlaps — clip count is content-driven, snapped to sentence boundaries.
- **compose** is the "editor": for each clip it picks which sentences to keep and in what order (stitch setup→payoff, drop filler/dead air), and writes the TikTok caption + hashtags.
- **render** concatenates the chosen spans into one 9:16 clip with karaoke word-captions + a title banner.

### Pipeline reasoning (the "famous arxiv" part)

The pipeline borrows from established highlight-detection literature:

- **Shot boundary detection** as a structural prior — `PySceneDetect`'s `ContentDetector` (HSV histogram delta) is the workhorse from the TRECVID era. Without shot boundaries you get clips that cut mid-action.
- **Multimodal "virality" scoring** — classic VSUMM, DSN, and the more recent **CLIP-It** (Narasimhan et al., NeurIPS 2021) and **PGL-SUM** (Apostolidis et al., 2021) combine visual features with text/transcript signals. We approximate this cheaply and fuse two signals into one 0–100 engagement score: (a) an **LLM virality rubric** — hook / emotional peak / opinion bomb / revelation / conflict / quotable / story-peak / practical-value, with a self-contained check — mirroring how Opus Clip / Klap score; and (b) **audio-energy** (librosa RMS), a training-free proxy for laughter / cheering / hype. `final = llm_weight·virality + audio_weight·energy`.
- **Adaptive selection ("auto-cut")** — instead of a fixed clip count, keep every candidate scoring above a threshold (derived from the user's *sensitivity* dial), then apply temporal **non-maximum suppression** to drop overlaps. The count emerges from the content. This threshold + NMS recipe is the standard for adaptive highlight selectors (cf. ClipsAI's data-driven cutoff, SamurAIGPT's overlap suppression); the per-window NMS lineage traces to **A-LSTM** (Zhang et al., 2018).
- **Buzz from audio when speech is thin** — for silent / music-only / non-narrated footage the transcript is empty, so scoring falls back to **audio-energy peaks** (`scipy.signal.find_peaks` over the RMS curve) instead of a flat uniform score.
- **Sentence-aware boundaries** — clips snap to transcript sentence boundaries: they **start at the top of a sentence** (so you don't drop into the middle of a thought) and **end when the thought finishes**, growing toward the target length within the min/max bounds. This is the difference between a clip that feels intentional and one that's chopped mid-word.
- **Composition, not just cutting** — the compose agent treats clip-building as **sentence-level extractive composition** (cf. MMR / submodular summarization, query-focused SH-DPP, and the coherence-reranking patent US12368938). It can keep a setup and jump to its payoff (question→answer), drop filler and dead air *within* a clip, and lead with the strongest line — then render concatenates the spans. Working at sentence granularity keeps timestamps grounded (the LLM picks ids, never invents times) and cuts coherent.
- **TikTok format** — 9:16 vertical; **word-by-word captions** (big, bold, centered, a few words at a time, built from Whisper word timestamps via an ASS subtitle track) plus a **title banner** across the top with the clip's "buzz" title. Burned-in captions boost retention significantly per Meta/TikTok creator research; 30–60s sweet spot.

The LLM isn't doing video understanding — it's doing what LLMs are good at: ranking text spans (transcript chunks aligned to shots) for shareability. Cheap and fast on `gpt-oss:20b`.

## Quick start

Dependencies are managed with [uv](https://docs.astral.sh/uv/). Install it first
if you don't have it (`curl -LsSf https://astral.sh/uv/install.sh | sh`, or
`winget install astral-sh.uv` on Windows).

```bash
# 1. Install system deps
sudo apt install ffmpeg                    # Ubuntu
brew install ffmpeg                        # macOS

# 2. Create the venv and install Python deps
uv sync                                     # creates .venv/ and installs from pyproject.toml

# 3. Configure
cp .env.example .env
# Edit .env — put your OLLAMA_API_KEY (https://ollama.com/settings/keys)

# 4. Run
uv run uvicorn app.main:app --reload --port 8000
# Open http://localhost:8000
```

`uv sync` creates and manages `.venv/` for you, so there's no separate
activate step — prefix commands with `uv run`. (If you prefer an activated
shell: `source .venv/bin/activate` on macOS/Linux, `.venv\Scripts\activate`
on Windows.)

## Configuration

`.env` keys:

| Key | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `ollama/gpt-oss:120b` | Any LiteLLM model string |
| `LLM_API_BASE` | `https://ollama.com` | Ollama Cloud endpoint |
| `OLLAMA_API_KEY` | — | Required for Ollama Cloud |
| `WHISPER_MODEL` | `base` | `tiny`, `base`, `small`, `medium`, `large-v3` |
| `WHISPER_DEVICE` | `cpu` | Use `cuda` if you have a GPU |
| `VERTICAL` | `true` | Crop to 9:16 |
| `BURN_CAPTIONS` | `true` | Burn TikTok-style karaoke word captions (bottom) |
| `BURN_TITLE` | `true` | Burn the clip's "buzz" title as a banner (top) |
| `COMPOSE` | `true` | LLM "editor": stitch setup→payoff, drop dead air, write caption/hashtags |
| `LLM_WEIGHT` | `0.7` | Weight of the LLM virality score in the fusion |
| `AUDIO_WEIGHT` | `0.3` | Weight of the audio-energy "buzz" score in the fusion |

**Auto-cut parameters are set per video in the web UI**, not in `.env`. Each job picks its own:

- **Sensitivity** (0–1 dial) — strict ↔ generous; drives the score threshold (≈70 strict … ≈40 generous on the 0–100 scale). Higher = more clips.
- **Max clips** — optional ceiling (`0` = fully automatic count).
- **Min / target / max seconds** — clip duration bounds.

The defaults that pre-fill the form live in [app/config.py](app/config.py). There is no "number of clips" input — the count is whatever clears the threshold.

Switch providers without code changes:
```bash
LLM_MODEL=gpt-4o-mini OPENAI_API_KEY=sk-...
LLM_MODEL=anthropic/claude-opus-4-5 ANTHROPIC_API_KEY=sk-...
LLM_MODEL=groq/llama-3.3-70b-versatile GROQ_API_KEY=...
LLM_MODEL=ollama/gpt-oss:20b           # local Ollama, no key
```

**Ollama Cloud vs local.** Ollama Cloud (`LLM_API_BASE=https://ollama.com`)
authenticates with a bearer token, which LiteLLM's native `ollama/` provider
does *not* send (you'd get `OllamaException - unauthorized`). So when the base
URL points at `ollama.com` and an `OLLAMA_API_KEY` is set, [llm.py](app/llm.py)
auto-routes through Ollama's **OpenAI-compatible** endpoint (`/v1`, with the key
as a bearer token). Local Ollama (any other base URL) keeps the native provider
and needs no key. Either way you keep writing `LLM_MODEL=ollama/<model>`.

## Project layout

```
clipforge/
├── app/
│   ├── main.py              FastAPI app + SSE progress stream
│   ├── graph.py             LangGraph wiring
│   ├── state.py             Shared TypedDict state
│   ├── config.py            Pydantic settings
│   ├── llm.py               LiteLLM wrapper
│   ├── agents/
│   │   ├── ingest.py        yt-dlp / upload handling
│   │   ├── shots.py         PySceneDetect
│   │   ├── transcribe.py    faster-whisper
│   │   ├── audio.py         librosa RMS energy ("buzz" signal)
│   │   ├── score.py         LLM virality rubric fused with audio energy
│   │   ├── select.py        Adaptive threshold + NMS, sentence-aware cuts
│   │   ├── compose.py       LLM editor: stitch setup→payoff + caption/hashtags
│   │   └── render.py        ffmpeg concat 9:16 + ASS karaoke captions + title
│   ├── templates/index.html
│   └── static/app.js, style.css
├── pyproject.toml           uv-managed deps (run `uv sync`)
├── .env.example
└── README.md
```

## Limits & honest caveats

- Whisper on CPU is slow on long videos. Use `WHISPER_MODEL=tiny` for testing or `WHISPER_DEVICE=cuda`.
- The LLM scores transcript chunks, not pixels. For footage without narration (sports, music, vlogs) there's no transcript, so scoring falls back to **audio-energy peaks** alone — it'll still surface the loud/high-energy moments, but without semantic ranking the scores cluster, so tune sensitivity (or set max clips) to taste. Composition (stitching, captions, hashtags) needs a transcript, so audio-only clips are single-cut with generic hashtags.
- **Composition** runs one LLM call per selected clip, so it adds latency proportional to clip count, and the editor occasionally misjudges a cut. Set `COMPOSE=false` to fall back to plain sentence-aware single cuts.
- YouTube downloads respect `yt-dlp`'s usual restrictions. Some videos are region-locked or members-only.
- Vertical crop is a center-crop. There's no face-tracking. (Easy upgrade: swap the crop filter for one driven by `mediapipe` face detection.)
