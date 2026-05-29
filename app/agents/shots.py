"""Shot/scene detection via PySceneDetect ContentDetector (HSV histogram delta).

Why this works: shot boundaries are the natural "atomic units" of a video. Cutting
clips that respect shot boundaries is the difference between a clip that feels
intentional and one that feels chopped. This is the same primitive used by
TRECVID-era summarization research and modern tools like Adobe Sensei.
"""
from __future__ import annotations

from scenedetect import detect, ContentDetector

from ..state import GraphState, Shot


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    log.append("[shots] running PySceneDetect ContentDetector")

    # threshold=27 is the library default; lower = more sensitive (more shots).
    # min_scene_len in frames; 15 ≈ 0.5s at 30fps.
    scenes = detect(
        state["video_path"],
        ContentDetector(threshold=27.0, min_scene_len=15),
        show_progress=False,
    )

    shots: list[Shot] = []
    if not scenes:
        # Single-shot video (or detection failed) — treat whole video as one shot.
        shots.append(Shot(index=0, start=0.0, end=state["video_duration"],
                          duration=state["video_duration"]))
    else:
        for i, (start, end) in enumerate(scenes):
            s = start.get_seconds()
            e = end.get_seconds()
            shots.append(Shot(index=i, start=s, end=e, duration=e - s))

    log.append(f"[shots] detected {len(shots)} shots")
    return {
        **state,
        "shots": shots,
        "status": "shots_detected",
        "progress": 0.25,
        "log": log,
    }
