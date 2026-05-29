"""Parallel analyze node.

Shot detection, transcription, and audio-energy analysis are independent — they
all read the source video and produce different state keys. Running them
sequentially is wasteful, so this node fans them out across a thread pool. Each
underlying library (PySceneDetect/OpenCV, faster-whisper/CTranslate2, librosa)
releases the GIL during native compute, so threads give real concurrency.

Wall-clock for this phase becomes `max(shots, transcribe, audio)` instead of
their sum. Transcription dominates, so the saving is roughly the cost of the
two cheaper passes.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from ..state import GraphState
from . import audio as _audio
from . import shots as _shots
from . import transcribe as _transcribe


def _safe_call(label: str, fn, state: GraphState):
    """Run `fn(state)` with a private log so parallel branches don't race the
    shared list. Returns (label, result_dict_or_None, error_or_None, seconds)."""
    branch_in = {**state, "log": []}
    t0 = time.time()
    try:
        result = fn(branch_in)
        return label, result, None, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return label, None, e, time.time() - t0


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    log.append("[analyze] running shot_detect + transcribe + audio in parallel")
    t0 = time.time()

    tasks = (
        ("shots", _shots.run),
        ("transcribe", _transcribe.run),
        ("audio", _audio.run),
    )
    results: dict[str, dict | None] = {}
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="analyze") as pool:
        futures = [pool.submit(_safe_call, label, fn, state) for label, fn in tasks]
        for fut in futures:
            label, result, err, dt = fut.result()
            if err is not None:
                log.append(f"[analyze] {label} FAILED after {dt:.1f}s: {err}")
                results[label] = None
                continue
            # Merge that branch's log lines into the main log (preserving order
            # within a branch, but parallel branches interleave by completion).
            log.extend(result.get("log", []))
            log.append(f"[analyze] {label} done in {dt:.1f}s")
            results[label] = result

    log.append(f"[analyze] parallel phase done in {time.time() - t0:.1f}s "
               f"(serial would have been ~{sum(r.get('_dt',0) for r in results.values() if r):.0f}s)")

    merged: GraphState = {**state, "status": "analyzed", "progress": 0.65, "log": log}
    if results.get("shots"):
        merged["shots"] = results["shots"].get("shots", [])
    if results.get("transcribe"):
        merged["transcript"] = results["transcribe"].get("transcript", [])
        merged["words"] = results["transcribe"].get("words", [])
    if results.get("audio"):
        merged["audio_energy"] = results["audio"].get("audio_energy", [])
    return merged
