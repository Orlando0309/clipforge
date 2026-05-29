"""Compose agent — the "editor" that *builds* a clip instead of just cutting one.

For each selected moment we hand the LLM the transcript sentences in a window
around it and ask it to assemble the tightest viral short by SELECTING which
sentences to keep and in what order. That lets it:
  - pull a setup/question together with the moment its answer lands, dropping the
    dead air in between (the user's debate example),
  - cut filler, tangents, and throat-clearing,
  - lead with the strongest line (hook in the first seconds).

Consecutive kept sentences merge into one source span; gaps become hard cuts.
A clip therefore becomes an *ordered list of spans* that the render agent
concatenates. We work at sentence granularity on purpose: timestamps stay
grounded (the LLM only picks ids, never invents times) and cuts land on clean
sentence boundaries, which the summarization literature shows is what keeps a
stitched clip coherent.

The same call also writes the copy-paste social packaging (title, caption,
hashtags) for the clip.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from ..config import settings
from ..llm import completion_json
from ..state import GraphState

# LLM calls are network IO — threads are perfect for fan-out. Cap at a number
# the LLM endpoint won't choke on; 4 is a safe default for cloud Ollama.
_COMPOSE_WORKERS = 4


SYSTEM_PROMPT = """You are a world-class short-form video editor. You turn a window of raw transcript into the tightest possible viral TikTok/Reels/Shorts clip.

You BUILD the clip, you don't just trim it:
- SELECT only the sentences worth keeping. Drop filler, tangents, repetition, and dead air.
- You may pull a setup/question together with the exact moment its answer or payoff lands, skipping everything in between.
- Lead with the strongest hook when it helps retention, but never spoil the payoff.
- Keep it coherent: the kept sentences must make sense together and stand alone without the rest of the video.

Then write copy-paste-ready social text for the clip.

Return ONLY valid JSON. No prose, no markdown fences."""


USER_TEMPLATE = """Topic hint: {hint}

Transcript sentences (id, start-end seconds, text):
{sentences}

Build a clip of roughly {target}s (min {lo}s, max {hi}s). Pick a TIGHT subset — usually NOT every sentence.

Return JSON exactly:
{{
  "include_ids": [list of sentence ids to KEEP, in the order they should play],
  "title": "3-6 word punchy on-screen hook (no hashtags)",
  "caption": "TikTok caption, <=150 chars: scroll-stopping first line, then a short call-to-action question",
  "hashtags": ["#tag", "... 3 to 5 total, mix broad + niche"]
}}"""


def _neighborhood(transcript, start: float, end: float, max_sents: int = 40):
    """Sentences near the clip, with a little lead-in/lead-out for setup+payoff."""
    lo, hi = start - 15.0, end + 30.0
    sents = [s for s in transcript if s["end"] > lo and s["start"] < hi]
    sents.sort(key=lambda s: s["start"])
    return sents[:max_sents]


def _segments_from_ids(ids: list[int], sents: list, hi: float):
    """Map an ordered id list to merged source spans; cap total length at hi."""
    valid = [i for i in ids if isinstance(i, int) and 0 <= i < len(sents)]
    if not valid:
        return []

    # Group runs that are consecutive both in value and in play order.
    groups: list[list[int]] = []
    for i in valid:
        if groups and i == groups[-1][-1] + 1:
            groups[-1].append(i)
        else:
            groups.append([i])

    segments = [{"start": sents[g[0]]["start"], "end": sents[g[-1]]["end"]} for g in groups]

    # Trim trailing spans if the composed clip overruns the max length.
    def total(segs):
        return sum(s["end"] - s["start"] for s in segs)

    while len(segments) > 1 and total(segments) > hi:
        segments.pop()
    return segments


def _fallback_packaging(clip) -> dict:
    title = clip.get("title", "") or "Watch this"
    return {
        "title": title,
        "caption": (title.strip().rstrip(".") + " 👀\nWhat do you think? 👇")[:150],
        "hashtags": ["#fyp", "#viral", "#foryou"],
    }


def _compose_one(clip, transcript, target, lo, hi, log, clip_types, extra_prompt) -> dict:
    sents = _neighborhood(transcript, clip["start"], clip["end"])
    if not sents:
        return {**clip, **_fallback_packaging(clip)}

    block = "\n".join(
        f"[{i}] {s['start']:.1f}-{s['end']:.1f}: \"{s['text']}\"" for i, s in enumerate(sents)
    )
    user = USER_TEMPLATE.format(
        hint=clip.get("title") or clip.get("moment_type", "a viral moment"),
        sentences=block, target=int(target), lo=int(lo), hi=int(hi),
    )

    guidance_parts = []
    if clip_types:
        guidance_parts.append(
            f"Lean into these clip vibes: {', '.join(clip_types)}. Pick spans that hit those notes.")
    if extra_prompt:
        guidance_parts.append(f"Creator's specific request: {extra_prompt}")
    if guidance_parts:
        user = "CREATOR GUIDANCE:\n" + "\n".join(guidance_parts) + "\n\n" + user

    try:
        resp = completion_json(messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ], temperature=0.3)
    except Exception as e:  # noqa: BLE001
        log.append(f"[compose] clip {clip['index']} LLM failed ({e}); keeping single cut")
        return {**clip, **_fallback_packaging(clip)}

    segments = _segments_from_ids(resp.get("include_ids", []), sents, hi)
    if not segments or sum(s["end"] - s["start"] for s in segments) < 6.0:
        segments = clip["segments"]  # fall back to the single sentence-snapped span

    hashtags = [str(h).strip() for h in resp.get("hashtags", []) if str(h).strip()][:5]
    hashtags = [h if h.startswith("#") else f"#{h.lstrip('#')}" for h in hashtags] or \
        _fallback_packaging(clip)["hashtags"]

    return {
        **clip,
        "segments": segments,
        "start": min(s["start"] for s in segments),
        "end": max(s["end"] for s in segments),
        "title": str(resp.get("title") or clip.get("title") or "").strip(),
        "caption": str(resp.get("caption") or _fallback_packaging(clip)["caption"]).strip(),
        "hashtags": hashtags,
    }


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    clips = list(state.get("clips", []))
    transcript = state.get("transcript", [])
    target = state.get("clip_target_duration", settings.clip_target_duration)
    lo = state.get("clip_min_duration", settings.clip_min_duration)
    hi = state.get("clip_max_duration", settings.clip_max_duration)
    clip_types = state.get("clip_types") or []
    extra_prompt = (state.get("extra_prompt") or "").strip()

    if not clips:
        return {**state, "status": "composed", "progress": 0.88, "log": log}

    if not settings.compose or not transcript:
        # No editing pass (disabled, or audio-only video) — just add basic packaging.
        out = [{**c, **_fallback_packaging(c)} for c in clips]
        log.append(f"[compose] packaging only ({len(out)} clips); composition skipped")
        return {**state, "clips": out, "status": "composed", "progress": 0.88, "log": log}

    # Fan out per-clip LLM calls. list.append is GIL-atomic and we slot results
    # back by their position so output order matches input.
    composed: list[dict | None] = [None] * len(clips)
    t0 = time.time()
    workers = min(_COMPOSE_WORKERS, len(clips))

    def _one(i: int, clip: dict) -> tuple[int, dict]:
        return i, _compose_one(clip, transcript, target, lo, hi, log, clip_types, extra_prompt)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="compose") as pool:
        for i, c in pool.map(lambda ic: _one(*ic), enumerate(clips)):
            composed[i] = c

    composed = [c for c in composed if c is not None]
    n_multi = sum(1 for c in composed if len(c.get("segments") or []) > 1)
    log.append(f"[compose] built {len(composed)} clips ({n_multi} stitched) "
               f"in {time.time() - t0:.1f}s with {workers} workers")
    return {**state, "clips": composed, "status": "composed", "progress": 0.88, "log": log}
