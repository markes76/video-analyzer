# Video Analyzer

A Gemini-powered video analysis pipeline that watches screen recordings and produces structured observation notes. Built for workflow analysis — upload videos of someone's workday and get detailed, timestamped documentation of every action, tool switch, and spoken comment.

## How It Works

The pipeline uses Google's Gemini model with native video understanding to "watch" recordings and extract structured data. It runs in two stages:

1. **Per-Video Analysis** — Each video is uploaded to Gemini and analyzed against a detailed observation prompt. The prompt instructs the model to log every action, tool interaction, spoken word, and friction point it observes. Each video receives continuity context from the previous one, so tasks spanning multiple recordings aren't lost.

2. **Consolidation** — All per-video observation files are merged into a single deduplicated master document with tool inventories, task inventories, data flow maps, and friction logs.

### Prompt-Driven Observation

The analysis is entirely prompt-driven. The built-in prompt template is designed for CEM (Customer Engagement Manager) workflow observation, but **you can customize the prompt for any role or analysis goal**. The prompt controls:

- What the model looks for (tool usage, spoken dialogue, data transfers, friction points)
- How output is structured (tables, task blocks, continuity notes)
- What level of detail is captured (every click vs. high-level summaries)
- What languages to transcribe and translate

Edit `OBSERVATION_PROMPT_TEMPLATE` and the consolidation prompt in `analyze_videos.py` to tailor the analysis to your use case.

## Quick Start

### Prerequisites

- Python 3.10+
- A [Google AI Studio](https://aistudio.google.com/) API key with Gemini access

### Install

```bash
pip install google-genai
```

### Prepare Your Videos

Place your screen recordings in the project root. Update the `VIDEO_FILES` list in `analyze_videos.py` to match your filenames:

```python
VIDEO_FILES = [
    WORKSPACE / "recording_part1.mp4",
    WORKSPACE / "recording_part2.mp4",
    # ...add as many as needed
]
```

### Run

```bash
# Full pipeline (analyze all videos + consolidate)
PYTHONUNBUFFERED=1 GEMINI_API_KEY="your-key" python3 analyze_videos.py

# Analyze videos only (skip consolidation)
GEMINI_API_KEY="your-key" python3 analyze_videos.py your-key phase1

# Consolidate only (from existing observation files)
GEMINI_API_KEY="your-key" python3 analyze_videos.py your-key consolidate
```

`PYTHONUNBUFFERED=1` ensures progress output is visible when running in the background.

### Choose a Model

The default model is `gemini-2.5-pro`. Override with:

```bash
GEMINI_MODEL=gemini-2.5-flash GEMINI_API_KEY="your-key" python3 analyze_videos.py
```

| Model | Best For |
|-------|----------|
| `gemini-2.5-pro` | Highest quality observation (default) |
| `gemini-2.5-flash` | Faster and cheaper, slightly less thorough |
| `gemini-3-flash-preview` | Newer frontier model, lower cost |
| `gemini-3.1-pro-preview` | Most advanced reasoning |

## Output

The pipeline produces:

- `observations/` — One markdown file per video with structured observation notes (activity logs, tool inventories, task extractions, notable moments, continuity notes)
- A consolidated markdown file merging all observations into a single deduplicated document

### Resume-Safe

If the pipeline is interrupted, re-running it skips videos that already have output files. Delete an observation file to re-process that video.

## Adapting the Prompts

The two prompts in `analyze_videos.py` control the entire analysis:

**`OBSERVATION_PROMPT_TEMPLATE`** — Sent with each video. Defines the 5-section observation structure: raw activity log, tools observed, task extraction, notable moments, and continuity notes. Customize this to change what the model looks for.

**`consolidation_prompt`** (inside `run_consolidation()`) — Sent with all observation files combined. Defines how to merge and deduplicate. Customize this to change the final output structure.

## Design Decisions

- **Sequential processing** — Each video feeds continuity notes to the next, preventing tasks that span recordings from being double-counted.
- **Low temperature (0.2)** — Optimized for factual observation, not creative generation.
- **65,536 max output tokens** — Prevents truncation on long recordings.
- **Observation-only prompting** — The model is instructed to observe and document, never to analyze or recommend. Separation of observation from analysis prevents confirmation bias.

## Privacy

Videos are uploaded to Google's Gemini File API for processing and explicitly deleted after each analysis. Google auto-deletes uploads after 48 hours regardless. No video data is stored permanently by the pipeline.

## License

MIT
