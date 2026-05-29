"""Audio-energy agent — the "buzz" signal.

Loudness / RMS-energy bursts are a cheap, training-free proxy for excitement:
laughter, cheering, raised voices, hype music, dramatic emphasis. We extract a
mono waveform with ffmpeg, compute short-time RMS at 1-second cadence, and
normalise it to 0..1. The score agent fuses this with the LLM's virality score
so energetic moments rise even when the transcript is thin (and so silent /
music-only video still produces sensible clips).

Reference: audio-energy peaks are the classic sports-highlight cue, and modern
clip tools (Spikes/StreamLadder) weight "audio energy" + "reaction intensity"
directly into their virality score.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..state import GraphState


def _extract_wav(src: str, dest: Path) -> bool:
    """Decode the source to 16 kHz mono PCM wav. Returns False if there's no audio."""
    cmd = [
        "ffmpeg", "-y", "-i", str(Path(src).resolve()),
        "-vn", "-ac", "1", "-ar", "16000",
        "-f", "wav", str(dest),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and dest.exists() and dest.stat().st_size > 44  # >wav header


def _energy_curve(wav_path: Path, sr: int = 16000) -> list[float]:
    """One normalised RMS value per second of audio (0..1)."""
    import librosa

    y, sr = librosa.load(str(wav_path), sr=sr, mono=True)
    if y.size == 0:
        return []

    # Frame at ~1-second cadence so the curve is indexable by integer second.
    rms = librosa.feature.rms(y=y, frame_length=sr, hop_length=sr, center=True)[0]
    if rms.size == 0:
        return []

    # Robust normalisation: scale by the 95th percentile so a single loud spike
    # doesn't flatten everything else, then clip to [0, 1].
    ref = float(np.percentile(rms, 95)) or float(rms.max()) or 1.0
    curve = np.clip(rms / ref, 0.0, 1.0)
    return [round(float(v), 4) for v in curve]


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    src = state["video_path"]

    curve: list[float] = []
    try:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "audio.wav"
            if _extract_wav(src, wav):
                curve = _energy_curve(wav)
                log.append(f"[audio] energy curve: {len(curve)}s, "
                           f"peak={max(curve) if curve else 0:.2f}")
            else:
                log.append("[audio] no audio stream — skipping energy analysis")
    except Exception as e:  # noqa: BLE001
        # Audio is a supplementary signal; never let it break the pipeline.
        log.append(f"[audio] energy analysis failed ({e}); continuing without it")
        curve = []

    return {
        **state,
        "audio_energy": curve,
        "status": "audio_analyzed",
        "progress": 0.60,
        "log": log,
    }
