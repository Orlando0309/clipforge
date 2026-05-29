"""Transcription via faster-whisper (CTranslate2 backend). Streams word timestamps."""
from __future__ import annotations

import threading

from ..config import settings
from ..state import GraphState, TranscriptSegment, Word

# Lazy import — faster-whisper pulls in CTranslate2 which is heavy.
# The lock guards against two threads racing the first-time model load (the
# analyze node may construct concurrent callers in the future).
_model = None
_pipeline = None
_model_lock = threading.Lock()


def _get_pipeline():
    """Load the model once and wrap it in a BatchedInferencePipeline.

    Batched inference chunks the audio (VAD-segmented) and decodes the chunks in
    parallel, which is several times faster than the sequential path for the same
    model/device — the single biggest transcription speedup available to us.
    """
    global _model, _pipeline
    with _model_lock:
        if _pipeline is None:
            from faster_whisper import WhisperModel, BatchedInferencePipeline
            _model = WhisperModel(
                settings.whisper_model,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
            _pipeline = BatchedInferencePipeline(model=_model)
    return _pipeline


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    log.append(f"[transcribe] faster-whisper model={settings.whisper_model} device={settings.whisper_device}")

    pipeline = _get_pipeline()
    # Bias decoding toward the video's own vocabulary (names, jargon, product
    # terms) — a near-free accuracy win that feeds scoring, composition, and
    # captions alike. Empty title -> None (no prompt).
    initial_prompt = (state.get("video_title") or "").strip() or None
    segments_iter, info = pipeline.transcribe(
        state["video_path"],
        batch_size=16,                # parallel chunk decoding (BatchedInferencePipeline)
        beam_size=1,                  # speed > marginal accuracy for our use case
        vad_filter=True,              # skip silence; big speedup
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,         # needed for TikTok-style word-by-word captions
        initial_prompt=initial_prompt,
    )

    transcript: list[TranscriptSegment] = []
    words: list[Word] = []
    for seg in segments_iter:
        transcript.append(TranscriptSegment(
            start=float(seg.start),
            end=float(seg.end),
            text=seg.text.strip(),
        ))
        for w in (seg.words or []):
            token = w.word.strip()
            if token:
                words.append(Word(start=float(w.start), end=float(w.end), word=token))

    log.append(f"[transcribe] {len(transcript)} segments, {len(words)} words, lang={info.language}")
    return {
        **state,
        "transcript": transcript,
        "words": words,
        "status": "transcribed",
        "progress": 0.55,
        "log": log,
    }
