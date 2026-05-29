"""Selection agent — adaptive "auto-cut" (no fixed clip count).

Instead of asking the user for N clips, we keep every candidate whose fused
engagement score clears a threshold, then suppress overlaps. The number of clips
emerges from the content: a flat video yields a couple, a buzz-dense one yields
many.

1. Derive a score threshold from the user's `sensitivity` dial
   (strict -> high threshold -> fewer clips; generous -> low -> more).
2. Keep all candidates scoring >= threshold (always keep at least the single
   best one, so we never return nothing).
3. Greedy non-maximum suppression over time, in score order: snap each window's
   edges to nearby shot boundaries, fit it to the target duration, and drop it
   if it overlaps an already-chosen clip.
4. Stop at the optional `max_clips` cap (0 = automatic), with a hard safety
   ceiling so a generous setting on a long video can't explode.

This is the standard threshold + temporal-NMS recipe used by adaptive highlight
selectors (cf. ClipsAI's data-driven cutoff, SamurAIGPT's overlap suppression).
"""
from __future__ import annotations

import math

from ..config import settings
from ..state import GraphState, ScoredSegment, Shot

# Sensitivity maps to a QUANTILE of *this video's own* score distribution, not
# an absolute cutoff. LLM virality scores cluster (even a "ruthless" rubric piles
# most segments into the 30-55 band), so a fixed 70/40 line gave 0 clips on one
# video and 30 on another — the auto-cut felt random. A relative cutoff makes the
# dial behave consistently: strict keeps only the top sliver, generous keeps most.
_STRICT_Q = 0.85     # sensitivity = 0.0 -> keep ~top 15%
_GENEROUS_Q = 0.30   # sensitivity = 1.0 -> keep ~top 70%
# Soft absolute floor: never surface pure filler just because it's a flat video's
# "best" moment. Anything below this is filler regardless of its percentile rank.
_ABSOLUTE_FLOOR = 35.0
_HARD_CEILING = 30   # never emit more than this many clips


def _threshold_for(sensitivity: float, scores: list[float]) -> float:
    """Quantile of the actual score distribution, clamped up to the filler floor."""
    s = min(1.0, max(0.0, sensitivity))
    q = _STRICT_Q - s * (_STRICT_Q - _GENEROUS_Q)
    if not scores:
        return _ABSOLUTE_FLOOR
    import numpy as np
    qthr = float(np.percentile(scores, q * 100.0))
    return max(_ABSOLUTE_FLOOR, qthr)


def _snap_to_shots(start: float, end: float, shots: list[Shot]) -> tuple[float, float]:
    """Snap window edges to the nearest shot boundary within 2s, if any."""
    if not shots:
        return start, end
    boundaries = sorted({s["start"] for s in shots} | {s["end"] for s in shots})

    def nearest(t: float, max_drift: float = 2.0) -> float:
        cand = min(boundaries, key=lambda b: abs(b - t))
        return cand if abs(cand - t) <= max_drift else t

    return nearest(start), nearest(end)


def _fit_duration(
    start: float,
    end: float,
    duration: float,
    target: float,
    lo: float,
    hi: float,
) -> tuple[float, float]:
    """Adjust the window so its length is between min and max, targeting target."""
    cur = end - start

    if lo <= cur <= hi:
        return start, end

    # Center on midpoint, expand/contract to target
    mid = (start + end) / 2
    new_start = max(0.0, mid - target / 2)
    new_end = min(duration, new_start + target)
    new_start = max(0.0, new_end - target)  # re-anchor if we hit the right edge
    return new_start, new_end


def _refine_with_transcript(
    seed_start: float,
    seed_end: float,
    transcript: list,
    target: float,
    lo: float,
    hi: float,
    duration: float,
) -> tuple[float, float]:
    """Snap a candidate window to sentence boundaries so clips start at the top
    of a sentence and end when a thought finishes — never mid-sentence.

    Start at the sentence that contains the seed start, then accumulate whole
    sentences until we reach the target length, always finishing the current
    sentence (within the max bound). This fixes both the mid-sentence starts and
    the hard time-cuts that lopped off explanations.
    """
    segs = sorted(transcript, key=lambda s: s["start"])
    if not segs:
        return seed_start, seed_end

    # Start sentence = the last one that begins at/before the seed start.
    start_idx = 0
    for i, s in enumerate(segs):
        if s["start"] <= seed_start + 0.05:
            start_idx = i
        else:
            break
    start = segs[start_idx]["start"]

    # Grow forward, completing whole sentences, until we hit the target length.
    end = segs[start_idx]["end"]
    j = start_idx
    while j < len(segs):
        end = segs[j]["end"]
        if end - start >= target:
            break
        j += 1

    # Too short? keep adding sentences until we clear the minimum.
    while end - start < lo and j + 1 < len(segs):
        j += 1
        end = segs[j]["end"]

    # Too long? walk back to the last sentence end that fits the max bound.
    if end - start > hi:
        trimmed = segs[start_idx]["end"]
        k = start_idx
        while k < len(segs) and segs[k]["end"] - start <= hi:
            trimmed = segs[k]["end"]
            k += 1
        # If even one sentence overflows the max, hard-cut as a last resort.
        end = trimmed if trimmed - start >= lo else min(start + hi, duration)

    return max(0.0, start), min(end, duration)


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    scored = list(state.get("scored", []))
    shots = state.get("shots", [])
    transcript = state.get("transcript", [])
    duration = state["video_duration"]

    # Per-video parameters (fall back to global defaults if unset).
    target = state.get("clip_target_duration", settings.clip_target_duration)
    lo = state.get("clip_min_duration", settings.clip_min_duration)
    hi = state.get("clip_max_duration", settings.clip_max_duration)
    sensitivity = state.get("sensitivity", settings.sensitivity)
    max_clips = state.get("max_clips", settings.max_clips)

    if not scored:
        log.append("[select] no scored windows; bailing out")
        return {**state, "clips": [], "status": "selected", "progress": 0.82, "log": log}

    scored.sort(key=lambda s: s["score"], reverse=True)

    threshold = _threshold_for(sensitivity, [c["score"] for c in scored])
    above = [c for c in scored if c["score"] >= threshold]
    if not above:
        # Never return nothing: keep the single strongest moment.
        above = scored[:1]

    cap = min(max_clips, _HARD_CEILING) if max_clips and max_clips > 0 else _HARD_CEILING

    chosen: list[ScoredSegment] = []
    suppressed = 0
    for cand in above:
        if len(chosen) >= cap:
            break
        if transcript:
            # Talking video: align to sentence boundaries for clean, complete clips.
            start, end = _refine_with_transcript(
                cand["start"], cand["end"], transcript, target, lo, hi, duration)
        else:
            # No transcript (e.g. music/audio-only): fall back to shot + time fit.
            start, end = _snap_to_shots(cand["start"], cand["end"], shots)
            start, end = _fit_duration(start, end, duration, target, lo, hi)
        if any(not (end <= c["start"] or start >= c["end"]) for c in chosen):
            suppressed += 1
            continue
        chosen.append({**cand, "start": start, "end": end})

    # Present clips in chronological order for the user
    chosen.sort(key=lambda s: s["start"])

    log.append(
        f"[select] threshold={threshold:.0f}/100 (sensitivity={sensitivity:.2f}) -> "
        f"{len(above)} above, chose {len(chosen)} (suppressed {suppressed})"
    )
    return {
        **state,
        "scored": scored,
        "clips": [
            {
                "index": i,
                "start": c["start"],
                "end": c["end"],
                # Default to a single contiguous span; the compose agent may
                # replace this with an ordered list of stitched spans.
                "segments": [{"start": c["start"], "end": c["end"]}],
                "score": c["score"],
                "moment_type": c.get("moment_type", "moment"),
                "title": c.get("title", ""),
                "hook": c.get("hook", ""),
                "reason": c.get("reason", ""),
                "caption": "",
                "hashtags": [],
                "text": c.get("text", ""),
                "output_path": "",
            }
            for i, c in enumerate(chosen)
        ],
        "status": "selected",
        "progress": 0.82,
        "log": log,
    }
