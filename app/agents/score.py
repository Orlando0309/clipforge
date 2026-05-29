"""Scoring agent — finds the "buzz" / MVP moments.

Two signals are fused into one 0..100 engagement score per candidate window:

1. **LLM virality** — the model rates each transcript window for *shareability*
   (would this stop someone scrolling?) against a rubric of viral moment types,
   and tags it with a moment type, a hook line, a title, and a one-line reason.
   This mirrors how Opus Clip / Klap / the open-source SamurAIGPT clipper score.
2. **Audio energy** — normalised RMS loudness over the window (see agents/audio.py),
   a training-free proxy for laughter / cheering / hype / emphasis.

final = (llm_weight * virality + audio_weight * energy) / (sum of weights)

When there's no transcript (silent / music-only video) we fall back to picking
the audio-energy peaks themselves as candidates, so the pipeline still surfaces
the high-energy moments instead of emitting a flat uniform score.

The downstream select agent turns these scores into clips via an adaptive
threshold (no fixed clip count).
"""
from __future__ import annotations

import math

from ..config import settings
from ..state import GraphState, ScoredSegment, TranscriptSegment


SYSTEM_PROMPT = """You find the most *shareable* moments in a video — the clips a creator would post to TikTok / Reels / Shorts to go viral.

Score each candidate segment 0-100 for VIRAL POTENTIAL (not general quality). A high score has at least one of these moment types:
- HOOK: an opening that creates instant curiosity ("the secret is...", "nobody talks about...")
- EMOTIONAL PEAK: laughter, awe, anger, vulnerability — a raw reaction
- OPINION BOMB: a bold, polarizing, or counter-intuitive take
- REVELATION: a surprising fact, stat, or confession
- CONFLICT: tension, disagreement, a callout
- QUOTABLE: a punchy one-liner that survives with no context
- STORY PEAK: the climax / twist / payoff of an anecdote
- PRACTICAL VALUE: a genuinely useful tip, hack, or insight

Be ruthless and use the FULL range. Most segments are filler and should score 20-50. Reserve 80+ for segments that would genuinely make someone stop scrolling.

Critically reward SELF-CONTAINED moments: a great clip makes sense on its own, without the rest of the video. Penalize setups that only pay off later, transitions, and throat-clearing.

Return ONLY valid JSON. No prose, no markdown fences."""


USER_TEMPLATE = """Video title: {title}

Here are {n} candidate segments. For each, return its viral score and metadata.

{segments_block}

Return JSON exactly like:
{{
  "scores": [
    {{
      "id": 0,
      "score": 82,
      "moment_type": "revelation",
      "title": "The mistake everyone makes",
      "hook": "Here's the part nobody tells you...",
      "reason": "A surprising, self-contained insight with a strong opening line.",
      "self_contained": true
    }}
  ]
}}
Every candidate id must appear exactly once. moment_type is one short label."""


def _windowize(
    transcript: list[TranscriptSegment],
    window_sec: float = 30.0,
    stride_sec: float = 15.0,
) -> list[dict]:
    """Sliding windows over the transcript. Each window aggregates segments
    whose start falls inside it."""
    if not transcript:
        return []
    end = transcript[-1]["end"]
    windows = []
    t = 0.0
    while t < end:
        wend = min(t + window_sec, end)
        text_parts = [s["text"] for s in transcript if s["start"] >= t and s["start"] < wend]
        if text_parts:
            windows.append({
                "start": t,
                "end": wend,
                "text": " ".join(text_parts).strip(),
            })
        t += stride_sec
    return windows


def _audio_score(curve: list[float], start: float, end: float) -> float:
    """Mean normalised audio energy over [start, end], scaled to 0..100."""
    if not curve:
        return 0.0
    lo = max(0, int(math.floor(start)))
    hi = min(len(curve), int(math.ceil(end)))
    if hi <= lo:
        return 0.0
    window = curve[lo:hi]
    return round(sum(window) / len(window) * 100.0, 1)


def _fuse(llm_score: float, audio_score: float, has_audio: bool) -> float:
    """Weighted fusion of virality + audio energy, normalised by the weights used."""
    if not has_audio:
        return round(llm_score, 1)
    w_llm, w_audio = settings.llm_weight, settings.audio_weight
    total = (w_llm + w_audio) or 1.0
    return round((w_llm * llm_score + w_audio * audio_score) / total, 1)


def _shot_indices_for_window(shots, start: float, end: float) -> list[int]:
    return [s["index"] for s in shots if s["end"] > start and s["start"] < end]


def _audio_only_fallback(state: GraphState) -> list[ScoredSegment]:
    """No transcript -> pick audio-energy peaks as candidate moments."""
    curve = state.get("audio_energy", [])
    duration = state["video_duration"]
    target = state.get("clip_target_duration", settings.clip_target_duration)

    if not curve:
        # Truly nothing to go on — uniform stride so we still emit something.
        out: list[ScoredSegment] = []
        step = max(target, 30)
        t = 0.0
        while t + step <= duration:
            out.append(_blank_segment(t, t + step, 50.0, 0.0,
                                      "uniform", "No transcript or audio signal."))
            t += step
        return out

    import numpy as np
    from scipy.signal import find_peaks

    arr = np.asarray(curve, dtype=float)
    # Peaks separated by at least the target duration, standing clear of the baseline.
    peaks, props = find_peaks(
        arr,
        prominence=max(0.1, float(arr.std())),
        distance=max(1, int(target)),
    )
    out = []
    for p in peaks:
        start = max(0.0, p - target / 2)
        end = min(duration, start + target)
        start = max(0.0, end - target)
        energy = _audio_score(curve, start, end)
        out.append(_blank_segment(start, end, energy, energy,
                                   "audio energy peak",
                                   "High-energy moment (loudness peak — laughter, cheer, or emphasis)."))
    return out


def _blank_segment(start, end, score, audio_score, moment_type, reason) -> ScoredSegment:
    return ScoredSegment(
        start=start, end=end, score=score, llm_score=0.0, audio_score=audio_score,
        moment_type=moment_type, title="", hook="", reason=reason,
        self_contained=True, text="", shot_indices=[],
    )


def _segments_block(windows: list[dict], indices: list[int]) -> str:
    return "\n\n".join(
        f"[id={i}] t={windows[i]['start']:.1f}-{windows[i]['end']:.1f}s\n\"{windows[i]['text']}\""
        for i in indices
    )


def _score_indices(
    windows: list[dict],
    indices: list[int],
    title: str,
    guidance: str,
    temperature: float = 0.2,
) -> dict[int, dict]:
    """Ask the LLM to score the given window indices. Returns {id: score_dict}.
    Raises on LLM/parse failure so the caller can decide how to recover."""
    from ..llm import completion_json

    user = USER_TEMPLATE.format(
        title=title, n=len(indices), segments_block=_segments_block(windows, indices),
    )
    if guidance:
        user = "CREATOR GUIDANCE:\n" + guidance + "\n\n" + user
    response = completion_json(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return {int(s["id"]): s for s in response.get("scores", []) if "id" in s}


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    transcript = state.get("transcript", [])
    shots = state.get("shots", [])
    curve = state.get("audio_energy", [])
    has_audio = bool(curve)

    if not transcript:
        log.append("[score] no transcript — scoring from audio energy peaks")
        scored = _audio_only_fallback(state)
        log.append(f"[score] {len(scored)} audio-energy candidates")
        return {**state, "scored": scored, "status": "scored", "progress": 0.75, "log": log}

    windows = _windowize(transcript, window_sec=30.0, stride_sec=15.0)
    log.append(f"[score] {len(windows)} windows -> LLM ({settings.llm_model})")

    title = state.get("video_title", "Untitled")

    # Creator's editorial bias: clip-type vibes + free-form guidance from the UI.
    types = state.get("clip_types") or []
    extra = (state.get("extra_prompt") or "").strip()
    guidance_parts = []
    if types:
        guidance_parts.append(
            f"Bias toward these moment vibes: {', '.join(types)}. Score those higher.")
    if extra:
        guidance_parts.append(f"Creator's specific request: {extra}")
    guidance = "\n".join(guidance_parts)
    if guidance:
        log.append(f"[score] bias: types={types or 'auto'} extra={'yes' if extra else 'no'}")

    try:
        score_by_id = _score_indices(windows, list(range(len(windows))), title, guidance)
    except Exception as e:  # noqa: BLE001
        log.append(f"[score] LLM call failed: {e}. Falling back to audio energy.")
        scored = _audio_only_fallback(state)
        return {**state, "scored": scored, "status": "scored", "progress": 0.75, "log": log}

    # The model sometimes omits ids (truncation, dropped lines). Those windows
    # used to silently score 0 and could never be selected — a real accuracy
    # leak. Re-ask for just the missing ids, then give any STILL missing a
    # neutral prior (median of what came back) rather than zeroing them out.
    missing = [i for i in range(len(windows)) if i not in score_by_id]
    if missing:
        log.append(f"[score] {len(missing)}/{len(windows)} windows missing from response; re-asking")
        try:
            score_by_id.update(_score_indices(windows, missing, title, guidance))
        except Exception as e:  # noqa: BLE001
            log.append(f"[score] re-ask failed ({e}); neutral prior for the rest")
        missing = [i for i in range(len(windows)) if i not in score_by_id]

    returned = sorted(float(s.get("score", 0.0)) for s in score_by_id.values())
    neutral = round(returned[len(returned) // 2], 1) if returned else 45.0
    if missing:
        log.append(f"[score] {len(missing)} windows still missing; assigning neutral={neutral}")

    scored: list[ScoredSegment] = []
    for i, w in enumerate(windows):
        s = score_by_id.get(i)
        if s is None:
            s, llm_score = {}, neutral
        else:
            llm_score = float(s.get("score", 0.0))
        audio_score = _audio_score(curve, w["start"], w["end"])
        fused = _fuse(llm_score, audio_score, has_audio)
        scored.append(ScoredSegment(
            start=w["start"],
            end=w["end"],
            score=fused,
            llm_score=llm_score,
            audio_score=audio_score,
            moment_type=str(s.get("moment_type", "")).strip() or "moment",
            title=str(s.get("title", "")).strip(),
            hook=str(s.get("hook", "")).strip(),
            reason=str(s.get("reason", "")).strip(),
            self_contained=bool(s.get("self_contained", True)),
            text=w["text"],
            shot_indices=_shot_indices_for_window(shots, w["start"], w["end"]),
        ))

    top = max((x["score"] for x in scored), default=0.0)
    log.append(f"[score] scored {len(scored)} windows "
               f"(fused max={top:.0f}, audio={'on' if has_audio else 'off'})")
    return {**state, "scored": scored, "status": "scored", "progress": 0.75, "log": log}
