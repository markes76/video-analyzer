#!/usr/bin/env python3
"""
Gemini-powered video analysis pipeline for CEM workflow observation.
Processes 10 screen recordings sequentially, producing structured observation
notes per the Phase 1 framework, then consolidates into a single file.
"""

import os
import sys
import time
import json
from pathlib import Path
from google import genai
from google.genai import types

WORKSPACE = Path(__file__).parent
OUTPUT_DIR = WORKSPACE / "observations"
OUTPUT_DIR.mkdir(exist_ok=True)

# Gemini models (March 2026):
#   gemini-2.5-pro        — Stable, proven video understanding (recommended)
#   gemini-2.5-flash      — Stable, fast & cheap
#   gemini-3-flash-preview — Newest frontier-class, lower cost than pro
#   gemini-3.1-pro-preview — Newest pro, most advanced reasoning
DEFAULT_MODEL = "gemini-2.5-pro"

VIDEO_FILES = [
    WORKSPACE / f"Recording1_part{i}.mp4" for i in range(1, 11)
]

OBSERVATION_PROMPT_TEMPLATE = """You are a meticulous field researcher analyzing a screen recording of Vitaly Kanevsky, a Customer Engagement Manager (CEM) at AppsFlyer. This is Part {part_num} of 10 recordings covering his full workday.

Your job is ONLY to observe and document — do NOT analyze, score, or recommend anything. Be an obsessively thorough observer.

{continuity_context}

Produce a structured observation document using this EXACT template. Fill every section completely.

# Recording Observation: Part {part_num} of 10

**Recording:** Part {part_num}
**Duration:** [state the actual video duration you see]
**Time-of-day estimate:** [If visible from system clock, calendar, or contextual clues — e.g., "Morning, approx 09:30" or "Unknown"]

---

## 1. RAW ACTIVITY LOG

Chronological log of EVERYTHING observed. One entry per distinct action or transition. Be exhaustive — log every tool switch, every click, every spoken word.

Format as a markdown table:

| Timestamp | Source | Activity Description | Tool/App | Notes |
|-----------|--------|---------------------|----------|-------|

Rules:
- Use video timestamps (MM:SS or HH:MM:SS format)
- Source must be one of: [AUDIO], [VISUAL], [AUDIO+VISUAL]
- Log tool/app switches as their own row (e.g., "Switches from Zendesk to Salesforce")
- Log copy-paste or manual data transfer actions explicitly
- Log wait times / loading screens if they last > 5 seconds
- Log any spoken commentary — capture the exact quote or close paraphrase in quotation marks
- Log interruptions (Slack ping, email notification, phone call, someone talking)
- If Vitaly narrates what he's doing, capture it verbatim
- If Vitaly does something silently, describe exactly what you see on screen
- Include the language being spoken (Hebrew, English, etc.)
- Note any visible account names, customer names, or ticket numbers (these help with cross-recording continuity)

## 2. TOOLS OBSERVED

Every tool, application, browser tab, website, or system Vitaly interacts with:

| Tool/Application | Approximate Screen Time | Actions Performed |
|-----------------|------------------------|-------------------|
| [Tool name] | [e.g., "~8 min", "brief — under 1 min"] | [e.g., "Searched tickets, updated status, added internal note"] |

If you can't identify a tool by name, describe its UI: "Unknown CRM-like interface with account tiles and health scores"

## 3. TASK EXTRACTION (Raw, Unscored)

Identify every distinct task or workflow Vitaly performs. A "task" is a discrete unit of work with a beginning and end, not a single click.

For EACH task, provide ALL of these fields:

### Task: [Short descriptive name]
- **Start timestamp:** [MM:SS]
- **End timestamp:** [MM:SS]
- **Duration:** [observed elapsed time]
- **Evidence source:** [AUDIO] / [VISUAL] / [AUDIO+VISUAL]
- **Description:** 2–3 sentences describing what Vitaly does, step by step
- **Tools used:** Which tools/apps are involved
- **Trigger:** What initiated this task? (Incoming ticket, scheduled activity, Slack message, self-initiated, continuation from previous recording, unknown)
- **Reactive or Proactive:** Reactive = triggered by external event. Proactive = Vitaly initiated it himself.
- **Repetition signal:** Does this look like something Vitaly does regularly? (Yes / Possibly / No / Can't tell). Note clues: does he navigate without hesitation? Does he say "I do this every day"? Does the workflow feel rehearsed?
- **Cross-tool data movement:** Does this task involve moving data between tools? If yes, describe the exact flow (e.g., "Copies account ID from Salesforce, pastes into Zendesk search")
- **Friction observed:** Any visible delays, errors, workarounds, double-checking, or manual steps that seem unnecessarily tedious. Be specific.

## 4. NOTABLE MOMENTS

Capture anything that doesn't fit neatly into the task log but matters:

- Complaints or frustrations Vitaly expresses (verbal or visible — sighs, head shaking, re-doing work)
- Workarounds he describes or demonstrates
- Moments where he explains his reasoning or decision-making process
- Instances where he mentions other team members, escalation paths, or processes
- Anything he says about how often he does a given task
- Any mention of tools he wishes he had, or features he wishes existed
- Breaks, transitions, or context-switching moments
- Comments about customers, accounts, or business context
- Any Hebrew dialogue — translate and note the original language

## 5. RECORDING CONTINUITY NOTES

- **Carried over from previous recording:** {carried_over}
- **Handoff to next recording:** Does this recording end mid-task? If yes, describe what's in progress so the next part can pick it up.
- **Recording gaps:** Any signs of time gaps (clock jumps, sudden context changes) that suggest the recording was paused or trimmed?

---

## CONTINUITY SUMMARY

Write exactly 2 sentences summarizing what Part {part_num} covered. Focus on: what types of work were done, which tools dominated, and any task that may continue into the next recording.

---

CRITICAL INSTRUCTIONS:
- Be EXHAUSTIVE. It is better to log 50 small actions than to miss 10 important ones.
- Capture ALL dialogue, especially Hebrew conversations — provide English translations.
- Note EVERY tool that appears on screen, even briefly.
- Track data movement between tools meticulously.
- When in doubt about what you're seeing, describe it rather than guessing.
- Do NOT skip "boring" or repetitive sections — those are often the highest automation targets.
- Pay special attention to: copy-paste actions, tab switching, re-typing information, waiting for pages to load, scrolling through lists, and searching for information.
"""


def get_continuity_context(part_num: int) -> tuple[str, str]:
    """Build continuity context from previous recording's output."""
    if part_num == 1:
        return (
            "This is the FIRST recording of the day. There is no prior context.",
            "N/A (this is Part 1)"
        )

    prev_file = OUTPUT_DIR / f"vitaly_recording_{part_num - 1:02d}.md"
    if prev_file.exists():
        content = prev_file.read_text()
        summary_marker = "## CONTINUITY SUMMARY"
        handoff_marker = "**Handoff to next recording:**"
        
        summary = ""
        if summary_marker in content:
            summary = content.split(summary_marker)[1].strip().split("\n---")[0].strip()
        
        handoff = ""
        if handoff_marker in content:
            handoff_section = content.split(handoff_marker)[1].strip()
            handoff = handoff_section.split("\n")[0].strip()

        context = f"""CONTEXT FROM PREVIOUS RECORDING (Part {part_num - 1}):
Previous summary: {summary}
Handoff notes: {handoff}

Check if this recording starts where Part {part_num - 1} left off. Note any continuity or gaps."""
        
        carried = f"Check against Part {part_num - 1} handoff notes above."
        return context, carried
    else:
        return (
            f"Note: Part {part_num - 1} observation file not found. Watch for mid-task starts.",
            f"Part {part_num - 1} observation not available — check for mid-task continuation."
        )


def upload_video(client, video_path: Path) -> object:
    """Upload video to Gemini File API, waiting for processing."""
    print(f"  Uploading {video_path.name} ({video_path.stat().st_size / 1e6:.0f} MB)...")
    
    uploaded = client.files.upload(file=str(video_path))
    print(f"  Upload complete. File URI: {uploaded.uri}")
    print(f"  Waiting for processing...")
    
    while True:
        file_info = client.files.get(name=uploaded.name)
        if file_info.state.name == "ACTIVE":
            print(f"  File is ACTIVE and ready.")
            break
        elif file_info.state.name == "FAILED":
            raise RuntimeError(f"File processing failed for {video_path.name}")
        print(f"  State: {file_info.state.name} — waiting 10s...")
        time.sleep(10)
    
    return uploaded


def analyze_recording(client, video_file, part_num: int, model: str) -> str:
    """Send video + prompt to Gemini and return the observation text."""
    continuity_ctx, carried_over = get_continuity_context(part_num)
    
    prompt = OBSERVATION_PROMPT_TEMPLATE.format(
        part_num=part_num,
        continuity_context=continuity_ctx,
        carried_over=carried_over,
    )
    
    print(f"  Sending to Gemini ({model})...")
    response = client.models.generate_content(
        model=model,
        contents=[video_file, prompt],
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=65536,
        ),
    )
    
    return response.text


def run_phase1(api_key: str, model: str = "gemini-2.5-pro"):
    """Process all 10 recordings sequentially."""
    client = genai.Client(api_key=api_key)
    
    for i in range(1, 11):
        part_num = i
        video_path = VIDEO_FILES[i - 1]
        output_path = OUTPUT_DIR / f"vitaly_recording_{part_num:02d}.md"
        
        if output_path.exists():
            print(f"\n[Part {part_num}] Already exists at {output_path.name} — skipping.")
            continue
        
        if not video_path.exists():
            print(f"\n[Part {part_num}] Video file not found: {video_path} — skipping.")
            continue
        
        print(f"\n{'='*60}")
        print(f"[Part {part_num}/10] Processing {video_path.name}")
        print(f"{'='*60}")
        
        try:
            uploaded = upload_video(client, video_path)
            observation = analyze_recording(client, uploaded, part_num, model)
            output_path.write_text(observation, encoding="utf-8")
            print(f"  ✓ Saved to {output_path.name}")
            
            # Clean up uploaded file
            try:
                client.files.delete(name=uploaded.name)
                print(f"  ✓ Cleaned up remote file.")
            except Exception:
                pass
                
        except Exception as e:
            print(f"  ✗ ERROR on Part {part_num}: {e}")
            error_path = OUTPUT_DIR / f"vitaly_recording_{part_num:02d}_ERROR.txt"
            error_path.write_text(str(e), encoding="utf-8")
            continue
    
    print(f"\n{'='*60}")
    print("Phase 1 recording analysis complete.")
    print(f"{'='*60}")


def run_consolidation(api_key: str, model: str = "gemini-2.5-pro"):
    """Read all 10 observation files and produce the consolidated file."""
    client = genai.Client(api_key=api_key)
    
    all_observations = []
    for i in range(1, 11):
        path = OUTPUT_DIR / f"vitaly_recording_{i:02d}.md"
        if path.exists():
            content = path.read_text(encoding="utf-8")
            all_observations.append(f"--- START OF PART {i} OBSERVATION ---\n{content}\n--- END OF PART {i} OBSERVATION ---")
        else:
            all_observations.append(f"--- PART {i}: NOT AVAILABLE ---")
    
    combined = "\n\n".join(all_observations)
    
    consolidation_prompt = """You are a senior research analyst. You have been given structured observation notes from 10 sequential screen recordings of Vitaly Kanevsky's full workday as a Customer Engagement Manager at AppsFlyer.

Your job is to consolidate all 10 observation files into a single master document. Follow this EXACT structure:

# Vitaly Kanevsky — Full Day Observation Consolidation

**Subject:** Vitaly Kanevsky, Customer Engagement Manager
**Date of recordings:** [if determinable from any recording]
**Total recordings:** 10
**Estimated total observed time:** [sum of all recording durations]
**Estimated workday coverage:** [rough assessment — does this look like a full 8-hour day, or partial?]

---

## A. COMPLETE TOOL INVENTORY

Merge ALL per-recording tool tables into a single deduplicated list.

| Tool/Application | Total Observed Time (across all recordings) | Frequency of Use (in how many of the 10 recordings) | Primary Actions |
|-----------------|---------------------------------------------|-----------------------------------------------------|-----------------|

## B. DEDUPLICATED TASK INVENTORY

Merge all tasks from all 10 recordings. If the same task type appears multiple times (e.g., Vitaly triages tickets in recordings 2, 5, and 8), consolidate into a single entry with:

- **Task name**
- **Occurrences:** List which recordings and timestamps
- **Total observed time across all occurrences**
- **Average duration per occurrence**
- **Evidence sources:** Aggregate [AUDIO], [VISUAL], [AUDIO+VISUAL]
- **Tools used**
- **Trigger type**
- **Reactive / Proactive**
- **Repetition confidence:** (High / Medium / Low) — based on how many times it appeared and contextual clues
- **Cross-tool data movement:** Consolidated description
- **Friction observed:** Consolidated description
- **Frequency estimate:** Based on observations. If 3+ times in one day = likely Daily. Once with routine signal = Daily or Weekly. Once with no signal = Ad-hoc or [NEEDS CLARIFICATION].

## C. DAILY WORKFLOW PATTERN

1. **Day structure:** How does the day break down?
2. **Reactive vs. proactive balance:** What percentage was reactive vs. proactive?
3. **Tool-switching frequency:** How often did Vitaly switch tools? Was there a dominant tool?
4. **Interruption patterns:** How often was he interrupted? What were interrupt sources?
5. **Longest uninterrupted work blocks:** Describe the longest focused stretches.
6. **Energy/engagement observations:** Any visible patterns in pace or engagement across the day?

## D. CROSS-TOOL DATA FLOWS

Every instance where Vitaly moved data between tools manually:

| Source Tool | Destination Tool | Data Transferred | Method (copy-paste, re-type, screenshot, etc.) | Recordings Where Observed |
|-------------|-----------------|------------------|------------------------------------------------|--------------------------|

## E. FRICTION LOG

All friction observations consolidated, sorted by severity/frequency:

| Friction Point | Description | Recordings Where Observed | Frequency | Estimated Time Wasted Per Occurrence |
|---------------|-------------|--------------------------|-----------|--------------------------------------|

## F. VITALY'S OWN COMMENTARY

Every instance where Vitaly expressed an opinion, wish, frustration, or explanation. Direct quotes or close paraphrases with attribution.

| Quote / Paraphrase | Recording | Timestamp | Context |
|--------------------|-----------|-----------|---------|

---

CRITICAL RULES:
- Do NOT invent tasks or observations not present in the source files.
- Do NOT analyze or recommend — just consolidate.
- Preserve specific timestamps and recording numbers in all references.
- When tasks span multiple recordings, note the full range.
- Include ALL tools, even ones used briefly.
- Include ALL quotes from Vitaly, even short ones.
- Flag any gaps or missing recordings.
- Be thorough — the Phase 2 analysis depends entirely on the quality of this consolidation.

Here are all 10 observation files:

""" + combined
    
    print("Sending consolidation request to Gemini...")
    response = client.models.generate_content(
        model=model,
        contents=[consolidation_prompt],
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=65536,
        ),
    )
    
    output_path = WORKSPACE / "vitaly_full_day_consolidated.md"
    output_path.write_text(response.text, encoding="utf-8")
    print(f"✓ Consolidation saved to {output_path.name}")


if __name__ == "__main__":
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        if len(sys.argv) > 1:
            api_key = sys.argv[1]
        else:
            print("Usage: python3 analyze_videos.py <GEMINI_API_KEY>")
            print("   or: GEMINI_API_KEY=... python3 analyze_videos.py")
            sys.exit(1)
    
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    print(f"Using model: {model}")
    print(f"  (Override with GEMINI_MODEL env var. Options: gemini-2.5-pro, gemini-2.5-flash, gemini-3-flash-preview, gemini-3.1-pro-preview)")
    
    mode = "all"
    if len(sys.argv) > 2:
        mode = sys.argv[2]
    
    if mode in ("all", "phase1"):
        run_phase1(api_key, model)
    
    if mode in ("all", "consolidate"):
        run_consolidation(api_key, model)
    
    print("\nDone. Output files are in the 'observations/' directory.")
    print("Consolidation file: vitaly_full_day_consolidated.md")
