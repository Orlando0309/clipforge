"""Shared state passed between LangGraph nodes."""
from __future__ import annotations

from typing import TypedDict, Optional


class Shot(TypedDict):
    """A detected scene boundary."""
    index: int
    start: float  # seconds
    end: float
    duration: float


class TranscriptSegment(TypedDict):
    start: float
    end: float
    text: str


class Word(TypedDict):
    """A single word with its timing — used for TikTok-style captions."""
    start: float
    end: float
    word: str


class ScoredSegment(TypedDict):
    start: float
    end: float
    score: float          # 0..100 fused engagement score (llm + audio)
    llm_score: float      # 0..100 virality from the LLM (0 if no transcript)
    audio_score: float    # 0..100 normalised audio energy over the window
    moment_type: str      # e.g. "hook", "emotional peak", "quotable", ...
    title: str            # short punchy title for the clip
    hook: str             # the opening line / why it grabs attention
    reason: str           # one-sentence "why this could pop"
    self_contained: bool  # makes sense without the rest of the video?
    text: str             # transcript excerpt
    shot_indices: list[int]


class Segment(TypedDict):
    """One source span that makes up part of a composed clip."""
    start: float
    end: float


class Clip(TypedDict):
    index: int
    start: float           # earliest source time across segments (for sorting)
    end: float             # latest source time across segments
    segments: list[Segment]  # ordered source spans concatenated at render time
    score: float           # 0..100 fused engagement score
    moment_type: str
    title: str             # on-clip hook/title banner text
    hook: str
    reason: str            # "why this could pop"
    caption: str           # ready-to-post TikTok caption (copy-paste)
    hashtags: list[str]    # 3..5 hashtags
    text: str
    output_path: str


class GraphState(TypedDict, total=False):
    """The blob that flows through the LangGraph."""
    job_id: str
    # Input
    source_type: str           # "upload" | "youtube"
    source_url: Optional[str]
    source_path: Optional[str]
    # Per-video clip parameters (set per job from the UI, not globally).
    # Auto-cut: the count is automatic. `sensitivity` (0..1) drives the score
    # threshold; `max_clips` (0 = no cap) is an optional ceiling.
    clip_min_duration: int
    clip_max_duration: int
    clip_target_duration: int
    sensitivity: float
    max_clips: int
    # Editorial bias: which "vibe" of clip the creator wants the agents to chase,
    # plus a free-form prompt to inject into score/compose for specific moments.
    clip_types: list[str]      # e.g. ["funny","quotable"]; [] = let AI decide
    extra_prompt: str          # free text guidance (<=500 chars)
    # Derived
    video_path: str            # local path after ingest
    video_duration: float
    video_title: str
    shots: list[Shot]
    transcript: list[TranscriptSegment]
    words: list[Word]           # word-level timestamps for captions
    audio_energy: list[float]   # normalised 0..1 RMS energy, one value per second
    scored: list[ScoredSegment]
    clips: list[Clip]
    # Progress
    status: str
    progress: float            # 0..1
    error: Optional[str]
    log: list[str]
