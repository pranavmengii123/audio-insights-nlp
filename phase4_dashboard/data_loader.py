"""
DashboardDataLoader: rule-based discovery + loading of Phase 1/2/3 output
JSON files for Phase 4 to render -- no model, no network, pure file I/O +
schema validation. Mirrors Phase 2/3's "swappable, deterministic first
pass" philosophy: this is what makes the dashboard usable end-to-end today
without needing a database or API layer, and it's what `tests/test_phase4_smoke.py`
exercises without ever importing `streamlit`.

A recording is identified by its "stem" (e.g. "meeting_demo" for
"meeting_demo_transcript.json"). The dashboard renders *progressively*:
a recording with only a transcript is still shown (Phase 2/3 sections say
"not run yet" instead of erroring), since a user may open the dashboard
partway through the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from phase1_asr.schemas import TranscriptionResult
from phase2_absa.schemas import ABSAResult, AspectMention
from phase3_summary.schemas import InsightsResult

_TRANSCRIPT_SUFFIX = "_transcript.json"
_ABSA_SUFFIX = "_absa.json"
_INSIGHTS_SUFFIX = "_insights.json"

# Shared color mapping so every rendering helper (badges, charts, chips)
# agrees on what "POSITIVE"/"NEGATIVE"/etc. look like.
SENTIMENT_COLORS: Dict[str, str] = {
    "POSITIVE": "#1a7f37",
    "NEGATIVE": "#cf222e",
    "MIXED": "#9a6700",
    "NEUTRAL": "#57606a",
}


@dataclass
class RecordingBundle:
    """Everything the dashboard needs for one recording, loaded from disk.

    `absa` / `insights` are None when that phase hasn't been run yet for
    this recording -- see module docstring on progressive rendering.
    """

    stem: str
    transcript: TranscriptionResult
    absa: Optional[ABSAResult]
    insights: Optional[InsightsResult]

    @property
    def phases_complete(self) -> int:
        return 1 + (self.absa is not None) + (self.insights is not None)


def discover_recordings(output_dir: str | Path) -> List[str]:
    """Returns recording stems that have at least a Phase 1 transcript JSON
    in `output_dir`, most-recently-modified first."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []
    transcript_files = sorted(
        output_dir.glob(f"*{_TRANSCRIPT_SUFFIX}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [p.name[: -len(_TRANSCRIPT_SUFFIX)] for p in transcript_files]


def load_recording(stem: str, output_dir: str | Path) -> RecordingBundle:
    """Loads whichever of transcript/ABSA/insights JSON exist for `stem`.

    Raises FileNotFoundError if even the Phase 1 transcript is missing --
    that's the one phase every recording must have to appear at all.
    """
    output_dir = Path(output_dir)

    transcript_path = output_dir / f"{stem}{_TRANSCRIPT_SUFFIX}"
    if not transcript_path.exists():
        raise FileNotFoundError(
            f"No Phase 1 transcript found for '{stem}' at {transcript_path}. "
            "Run phase1_demo.ipynb first."
        )
    transcript = TranscriptionResult.from_json_file(str(transcript_path))

    absa_path = output_dir / f"{stem}{_ABSA_SUFFIX}"
    absa = ABSAResult.from_json_file(str(absa_path)) if absa_path.exists() else None

    insights_path = output_dir / f"{stem}{_INSIGHTS_SUFFIX}"
    insights = InsightsResult.from_json_file(str(insights_path)) if insights_path.exists() else None

    return RecordingBundle(stem=stem, transcript=transcript, absa=absa, insights=insights)


def segment_aspect_map(absa: ABSAResult) -> Dict[int, List[AspectMention]]:
    """Groups AspectMentions by segment_id, for inline transcript highlighting."""
    mapping: Dict[int, List[AspectMention]] = {}
    for mention in absa.aspects:
        mapping.setdefault(mention.segment_id, []).append(mention)
    return mapping
