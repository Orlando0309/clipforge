"""Smoke tests for the pure-Python parts of the pipeline.

Doesn't touch ffmpeg, whisper, scenedetect, or the LLM. Just validates the
windowing / NMS / snap logic with handcrafted inputs.
"""
import sys
from pathlib import Path

# Stub out the heavy modules so importing the agents doesn't fail.
import types

# Stub litellm (heavy dep not needed for these tests)
fake_litellm = types.ModuleType("litellm")
fake_litellm.drop_params = False
fake_litellm.completion = lambda **kw: {"choices": [{"message": {"content": "{}"}}]}
sys.modules["litellm"] = fake_litellm

# pydantic_settings stub if not installed
try:
    import pydantic_settings  # noqa
except ImportError:
    fake = types.ModuleType("pydantic_settings")
    class _BS:
        def __init__(self, **kw): pass
    fake.BaseSettings = _BS
    fake.SettingsConfigDict = lambda **kw: {}
    sys.modules["pydantic_settings"] = fake

# Patch settings before importing select/score
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dataclasses import dataclass

@dataclass
class _FakeSettings:
    clip_min_duration: int = 30
    clip_max_duration: int = 60
    clip_target_duration: int = 45
    sensitivity: float = 0.5
    max_clips: int = 0
    llm_weight: float = 0.7
    audio_weight: float = 0.3
    ollama_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    llm_model: str = "ollama/test"
    llm_api_base: str = ""

# Patch the module before importing
import app.config as cfg_mod
cfg_mod.settings = _FakeSettings()

from app.agents import select as sel_mod
sel_mod.settings = cfg_mod.settings

# ─── Test 1: _windowize ─────────────────────────────────────────────────
from app.agents.score import _windowize

transcript = [
    {"start": 0, "end": 5, "text": "hello there"},
    {"start": 5, "end": 12, "text": "this is a test"},
    {"start": 12, "end": 20, "text": "of the windowing"},
    {"start": 30, "end": 40, "text": "second window content"},
    {"start": 50, "end": 65, "text": "and third"},
]
windows = _windowize(transcript, window_sec=20.0, stride_sec=10.0)
print(f"Test 1 (windowize): {len(windows)} windows produced")
for w in windows:
    print(f"  [{w['start']:.0f}-{w['end']:.0f}s] {w['text'][:50]}")
assert len(windows) >= 3, "Expected at least 3 windows"
assert any("hello" in w["text"] for w in windows), "First window should contain 'hello'"
print("  PASS\n")

# ─── Test 2: _snap_to_shots ─────────────────────────────────────────────
from app.agents.select import _snap_to_shots, _fit_duration

shots = [
    {"index": 0, "start": 0.0, "end": 12.0, "duration": 12.0},
    {"index": 1, "start": 12.0, "end": 31.5, "duration": 19.5},
    {"index": 2, "start": 31.5, "end": 65.0, "duration": 33.5},
    {"index": 3, "start": 65.0, "end": 90.0, "duration": 25.0},
]
# 11.0 should snap to 12.0 (boundary), 33.0 should snap to 31.5
s, e = _snap_to_shots(11.0, 33.0, shots)
print(f"Test 2 (snap): 11.0 -> {s}, 33.0 -> {e}")
assert s == 12.0
assert e == 31.5
# 50.0 has no boundary within 2s; should stay at 50.0
s, e = _snap_to_shots(50.0, 70.0, shots)
print(f"  no-snap case: 50.0 -> {s} (expected 50.0)")
assert s == 50.0
print("  PASS\n")

# ─── Test 3: _fit_duration ──────────────────────────────────────────────
# target/min/max now come per-video; pass them explicitly here.
TARGET, LO, HI = 45.0, 30.0, 60.0
# Window too short (10s) should expand toward target=45
s, e = _fit_duration(20.0, 30.0, 200.0, TARGET, LO, HI)
print(f"Test 3 (fit): 20-30 (10s) -> {s:.0f}-{e:.0f} ({e-s:.0f}s)")
assert (e - s) == 45, f"Expected 45s, got {e-s}"
# In-range window stays
s, e = _fit_duration(10.0, 50.0, 200.0, TARGET, LO, HI)
assert (s, e) == (10.0, 50.0)
print(f"  in-range stays: 10-50 -> {s}-{e}")
print("  PASS\n")

# ─── Test 4: adaptive select run (threshold, no fixed count) ─────────────
# Scores are now 0..100 (fused engagement). sensitivity=0.5 -> threshold=55,
# so the 50 and 40 candidates are filtered out; overlaps are suppressed.
scored = [
    {"start": 0,  "end": 30,  "score": 50.0, "reason": "ok",   "moment_type": "moment",   "text": "...", "shot_indices": [0,1]},
    {"start": 15, "end": 45,  "score": 85.0, "reason": "fire", "moment_type": "hook",     "text": "...", "shot_indices": [1,2]},
    {"start": 30, "end": 60,  "score": 70.0, "reason": "good", "moment_type": "quotable", "text": "...", "shot_indices": [2]},
    {"start": 60, "end": 90,  "score": 92.0, "reason": "best", "moment_type": "revelation","text": "...", "shot_indices": [3]},
    {"start": 90, "end": 120, "score": 40.0, "reason": "meh",  "moment_type": "moment",   "text": "...", "shot_indices": []},
]
state = {
    "scored": scored, "shots": shots, "video_duration": 200.0,
    "sensitivity": 0.5, "max_clips": 0,
    "clip_min_duration": 30, "clip_max_duration": 60, "clip_target_duration": 45,
    "log": [], "job_id": "test",
}
out = sel_mod.run(state)
clips = out["clips"]
print(f"Test 4 (adaptive select): chose {len(clips)} clips (no fixed count)")
for c in clips:
    print(f"  clip {c['index']}: {c['start']:.0f}-{c['end']:.0f}s "
          f"score={c['score']} [{c['moment_type']}] ({c['reason']})")

assert len(clips) > 0
# No overlaps in chosen
for i in range(len(clips) - 1):
    assert clips[i]["end"] <= clips[i+1]["start"], "Clips overlap!"
# Highest scorer (92 at 60-90) should be chosen
assert any(c["score"] == 92.0 for c in clips), "Top scorer not chosen"
# Sub-threshold candidates (50, 40) must NOT appear
assert all(c["score"] >= 55.0 for c in clips), "A sub-threshold clip leaked through"
# Metadata carried through to the clip
assert all("moment_type" in c for c in clips), "moment_type missing on clip"
print("  PASS\n")

# ─── Test 5: sensitivity controls clip count ─────────────────────────────
strict = sel_mod.run({**state, "sensitivity": 0.0})["clips"]   # threshold 70
generous = sel_mod.run({**state, "sensitivity": 1.0})["clips"]  # threshold 40
print(f"Test 5 (sensitivity): strict={len(strict)} generous={len(generous)} clips")
assert len(generous) >= len(strict), "Generous should yield >= strict"
print("  PASS\n")

print("ALL SMOKE TESTS PASSED [OK]")
