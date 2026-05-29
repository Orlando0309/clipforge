"""Render agent — TikTok-style vertical clips, composed from one or more spans.

A clip is a list of source spans (see the compose agent). We:
- cut each span and concatenate them (dropping the dead air between),
- (if VERTICAL) crop center to 9:16, scaled to 1080x1920,
- burn an ASS subtitle track with:
    * Caption — big, bold, centered, word-by-word with the **active word
      highlighted** (TikTok "karaoke"), built from word timestamps remapped onto
      the concatenated timeline (falls back to an even split of sentence text),
    * Title  — the clip's punchy "buzz" title as a banner across the top.

Single-span clips use ffmpeg's fast input-seek path; multi-span clips use a
trim+concat filtergraph. Either way the ASS is referenced by bare filename with
cwd=temp dir to dodge the Windows subtitles-path escaping trap.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import settings
from ..state import Clip, GraphState, Segment, TranscriptSegment, Word

# Each ffmpeg subprocess internally multi-threads (x264). Run a few concurrent
# renders to cut tail latency but not so many that we oversubscribe the CPU.
_RENDER_WORKERS = max(1, min(3, (os.cpu_count() or 4) // 2))

_CAP_BASE = "&H00FFFFFF&"   # white
_CAP_HILITE = "&H0000E6FF&"  # yellow (ASS is &HAABBGGRR)


# ─── word / timeline helpers ────────────────────────────────────────────────

def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    cs = int(round((t - int(t)) * 100))
    if cs >= 100:
        cs -= 100
        s += 1
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return (text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")
                .replace("\n", " ").strip())


def _abs_words(words: list[Word], transcript: list[TranscriptSegment],
               s: float, e: float) -> list[tuple[float, float, str]]:
    """Words (absolute time) within [s, e]. Real timestamps if available, else
    an even split of each overlapping sentence's text."""
    out: list[tuple[float, float, str]] = []
    if words:
        for w in words:
            if w["end"] > s and w["start"] < e:
                out.append((max(s, w["start"]), min(e, w["end"]), w["word"]))
        return out
    for seg in transcript:
        if seg["end"] <= s or seg["start"] >= e:
            continue
        toks = seg["text"].split()
        if not toks:
            continue
        a, b = max(seg["start"], s), min(seg["end"], e)
        step = max(0.12, (b - a) / len(toks))
        for k, tok in enumerate(toks):
            out.append((a + k * step, a + (k + 1) * step, tok))
    return out


def _remap_words(segments: list[Segment], words: list[Word],
                 transcript: list[TranscriptSegment]) -> list[tuple[float, float, str]]:
    """Project words from source spans onto the concatenated output timeline."""
    out: list[tuple[float, float, str]] = []
    offset = 0.0
    for seg in segments:
        s, e = seg["start"], seg["end"]
        for ws, we, word in _abs_words(words, transcript, s, e):
            out.append((offset + (ws - s), offset + (we - s), word))
        offset += (e - s)
    return out


def _chunk_words(rel_words, max_words=3, max_chars=20, max_dur=1.4):
    """Group consecutive words into short caption chunks (each chunk is a word list)."""
    chunks, cur = [], []
    for ws, we, tok in rel_words:
        cur.append((ws, we, tok))
        text = " ".join(t[2] for t in cur)
        if len(cur) >= max_words or len(text) >= max_chars or (cur[-1][1] - cur[0][0]) >= max_dur:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _karaoke_text(chunk, active_idx: int) -> str:
    """Chunk text with the active word highlighted via inline ASS overrides."""
    parts = []
    for j, (_, _, word) in enumerate(chunk):
        w = _ass_escape(word).upper()
        parts.append(f"{{\\c{_CAP_HILITE}}}{w}{{\\r}}" if j == active_idx else w)
    return " ".join(parts)


# ─── ASS / filtergraph ──────────────────────────────────────────────────────

def _build_ass(clip: Clip, words: list[Word], transcript: list[TranscriptSegment],
               ass_path: Path) -> bool:
    """Write the ASS (title banner + karaoke captions) on the OUTPUT timeline."""
    segments = clip.get("segments") or [{"start": clip["start"], "end": clip["end"]}]
    out_dur = sum(s["end"] - s["start"] for s in segments)
    play_w, play_h = (1080, 1920) if settings.vertical else (1920, 1080)

    cap_font = max(24, int(play_h * 0.032))
    cap_marginv = int(play_h * 0.18)
    title_font = max(20, int(play_h * 0.026))
    title_marginv = int(play_h * 0.06)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_w}
PlayResY: {play_h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Arial,{cap_font},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,4,2,2,90,90,{cap_marginv},1
Style: Title,Arial,{title_font},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,3,8,0,8,70,70,{title_marginv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []

    title = _ass_escape(clip.get("title") or "")
    if settings.burn_title and title:
        events.append(f"Dialogue: 0,{_ass_time(0)},{_ass_time(out_dur)},Title,,0,0,0,,{title.upper()}")

    if settings.burn_captions:
        rel = _remap_words(segments, words, transcript)
        for chunk in _chunk_words(rel):
            for j, (ws, we, _) in enumerate(chunk):
                we = min(we, out_dur)
                if we <= ws:
                    we = min(ws + 0.25, out_dur)
                events.append(
                    f"Dialogue: 0,{_ass_time(ws)},{_ass_time(we)},Caption,,0,0,0,,{_karaoke_text(chunk, j)}"
                )

    if not events:
        return False
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return True


def _vchain(ass_name: str | None) -> list[str]:
    parts: list[str] = []
    if settings.vertical:
        parts.append("crop=ih*9/16:ih")
        parts.append("scale=1080:1920:flags=lanczos")
    if ass_name is not None:
        parts.append(f"subtitles={ass_name}")
    return parts


def _filter_complex(segments: list[Segment], ass_name: str | None) -> tuple[str, str, str]:
    """trim+concat the spans, then crop/scale/subtitles. Returns (graph, vmap, amap)."""
    parts = []
    for i, seg in enumerate(segments):
        parts.append(f"[0:v]trim=start={seg['start']:.3f}:end={seg['end']:.3f},setpts=PTS-STARTPTS[v{i}]")
        parts.append(f"[0:a]atrim=start={seg['start']:.3f}:end={seg['end']:.3f},asetpts=PTS-STARTPTS[a{i}]")
    concat_in = "".join(f"[v{i}][a{i}]" for i in range(len(segments)))
    parts.append(f"{concat_in}concat=n={len(segments)}:v=1:a=1[cv][ca]")

    chain = _vchain(ass_name)
    if chain:
        parts.append(f"[cv]{','.join(chain)}[vout]")
        return ";".join(parts), "[vout]", "[ca]"
    return ";".join(parts), "[cv]", "[ca]"


_ENC = [
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
    "-c:a", "aac", "-b:a", "128k",
    "-movflags", "+faststart",
]


def _render_one(src: str, clip: Clip, transcript: list[TranscriptSegment],
                words: list[Word]) -> str:
    out_path = (settings.clip_dir / f"clip_{clip['index']:02d}_{int(clip['start'])}s.mp4").resolve()
    src_abs = str(Path(src).resolve())
    segments = clip.get("segments") or [{"start": clip["start"], "end": clip["end"]}]

    with tempfile.TemporaryDirectory() as td:
        ass_name = "captions.ass"
        has_subs = _build_ass(clip, words, transcript, Path(td) / ass_name)
        sub = ass_name if has_subs else None

        if len(segments) == 1:
            seg = segments[0]
            chain = _vchain(sub)
            vf = ",".join(chain) if chain else "null"
            cmd = ["ffmpeg", "-y",
                   "-ss", f"{seg['start']:.2f}", "-to", f"{seg['end']:.2f}",
                   "-i", src_abs, "-vf", vf, *_ENC, str(out_path)]
        else:
            graph, vmap, amap = _filter_complex(segments, sub)
            cmd = ["ffmpeg", "-y", "-i", src_abs,
                   "-filter_complex", graph, "-map", vmap, "-map", amap,
                   *_ENC, str(out_path)]

        # cwd=td lets the subtitles filter open the ASS file by bare name.
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=td)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed for clip {clip['index']}:\n"
                f"cmd: {' '.join(shlex.quote(c) for c in cmd)}\n"
                f"stderr: {result.stderr[-800:]}"
            )
    return str(out_path)


def run(state: GraphState) -> GraphState:
    log = state.get("log", [])
    clips = list(state.get("clips", []))
    transcript = state.get("transcript", [])
    words = state.get("words", [])
    src = state["video_path"]

    rendered: list[Clip] = []
    workers = min(_RENDER_WORKERS, max(1, len(clips)))
    t0 = time.time()

    def _do(clip):
        nseg = len(clip.get("segments") or [1])
        try:
            path = _render_one(src, clip, transcript, words)
            clip["output_path"] = path
            log.append(f"[render] clip {clip['index']} ({nseg} span(s), "
                       f"score={clip['score']:.0f}) ok")
            return clip
        except Exception as e:  # noqa: BLE001
            log.append(f"[render] clip {clip['index']} FAILED: {e}")
            return None

    if clips:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="render") as pool:
            for res in pool.map(_do, clips):
                if res is not None:
                    rendered.append(res)

    # Keep output order stable (input order) even though threads finish out of order.
    rendered.sort(key=lambda c: c["index"])
    log.append(f"[render] produced {len(rendered)}/{len(clips)} clips "
               f"in {time.time() - t0:.1f}s with {workers} workers")
    return {**state, "clips": rendered, "status": "done", "progress": 1.0, "log": log}
