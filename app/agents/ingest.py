"""Ingest agent: resolves source_url (YouTube) or source_path (upload) into a local mp4."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..config import settings
from ..state import GraphState


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip() or 0.0)


def _download_youtube(url: str, dest_dir: Path, job_id: str) -> tuple[Path, str]:
    """Use yt-dlp to fetch the best <=720p mp4. Returns (path, title)."""
    import yt_dlp

    out_template = str(dest_dir / f"{job_id}.%(ext)s")
    # Prefer <=720p (video+audio, then progressive), but fall back to the best
    # available so a video that has no matching <=720p stream still downloads
    # instead of raising "Requested format is not available".
    ydl_opts = {
        "format": "bv*[height<=720]+ba/b[height<=720]/bv*+ba/b/best",
        "merge_output_format": "mp4",
        "outtmpl": out_template,
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get("title", "youtube_video")
        # yt-dlp may rewrite the extension after merge
        for ext in ("mp4", "mkv", "webm"):
            candidate = dest_dir / f"{job_id}.{ext}"
            if candidate.exists():
                return candidate, title
    raise RuntimeError("yt-dlp finished but no output file was found.")


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    job_id = state["job_id"]
    log.append(f"[ingest] starting (source_type={state['source_type']})")

    if state["source_type"] == "youtube":
        path, title = _download_youtube(state["source_url"], settings.upload_dir, job_id)
    elif state["source_type"] == "upload":
        src = Path(state["source_path"])
        if not src.exists():
            raise FileNotFoundError(f"Uploaded file missing: {src}")
        # Normalise location/name
        path = settings.upload_dir / f"{job_id}{src.suffix}"
        if src.resolve() != path.resolve():
            shutil.copy(src, path)
        title = src.stem
    else:
        raise ValueError(f"Unknown source_type: {state['source_type']}")

    duration = _probe_duration(path)
    log.append(f"[ingest] resolved -> {path.name} ({duration:.1f}s)")

    return {
        **state,
        "video_path": str(path),
        "video_duration": duration,
        "video_title": title,
        "status": "ingested",
        "progress": 0.10,
        "log": log,
    }
