# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Gemini-powered video analysis pipeline for CEM (Customer Engagement Manager) workflow observation. Processes screen recordings of a CEM's workday through a two-phase framework: Phase 1 uses Gemini to produce structured observation notes per video, then consolidates them; Phase 2 (performed separately by an analyst/LLM) produces an actionable automation roadmap from the consolidated observations.

## Running the Pipeline

```bash
# Full run (Phase 1 analysis + consolidation)
PYTHONUNBUFFERED=1 GEMINI_API_KEY="<key>" python3 analyze_videos.py

# Phase 1 only (per-recording analysis)
GEMINI_API_KEY="<key>" python3 analyze_videos.py <key> phase1

# Consolidation only (merge existing observation files)
GEMINI_API_KEY="<key>" python3 analyze_videos.py <key> consolidate

# Override model (default: gemini-2.5-pro)
GEMINI_MODEL=gemini-2.5-flash GEMINI_API_KEY="<key>" python3 analyze_videos.py
```

Key: `PYTHONUNBUFFERED=1` is important — without it, progress output is hidden when running in the background.

## Architecture

**Single-file pipeline** (`analyze_videos.py`) with two phases in one script:

1. **Phase 1 — Sequential Video Analysis**: For each of 10 MP4 recordings, uploads to Gemini File API, sends video + structured observation prompt, saves markdown output to `observations/`, then deletes the remote file. Each recording receives continuity context from the previous one's output to avoid double-counting tasks that span recordings.

2. **Consolidation**: Reads all 10 observation files, sends combined text to Gemini with a consolidation prompt, outputs a single deduplicated master document.

**Resume-safe**: Re-running skips recordings that already have output files in `observations/`.

## Key Files

- `analyze_videos.py` — The pipeline script. Contains prompts, upload logic, analysis orchestration, and consolidation.
- `observations/vitaly_recording_NN.md` — Per-recording Phase 1 observation output (10 files).
- `vitaly_full_day_consolidated.md` — Merged consolidation of all 10 observations.
- `vitaly_ai_agent_roadmap.md` — Phase 2 final deliverable (AI agent automation roadmap).
- `PROJECT_DOCUMENTATION.md` — Full methodology, costs, lessons learned, and reusability guide.

## Dependencies

- Python 3 with `google-genai` SDK (`pip install google-genai`)
- A valid `GEMINI_API_KEY` environment variable
- Video files named `Recording1_part1.mp4` through `Recording1_part10.mp4` in the workspace root (not committed — ~2.3 GB total)

## Adapting for a Different Subject

1. Update `VIDEO_FILES` list in `analyze_videos.py` to point to new recordings.
2. Update the subject's name and role in `OBSERVATION_PROMPT_TEMPLATE` and `consolidation_prompt`.
3. Run the pipeline. Phase 2 analysis is performed separately.

## Design Decisions

- **Low temperature (0.2)** for factual observation, not creative generation.
- **65,536 max output tokens** to avoid truncation on long recordings.
- **Sequential processing** (not parallel) because each recording's continuity notes feed the next.
- **Observation/analysis separation** (two phases) prevents confirmation bias — Phase 1 captures everything without filtering.
