"""
Output schemas for Phase 3 (Summarization + Insights).

These Pydantic models are the CONTRACT between Phase 3 and Phase 4
(dashboard), mirroring the pattern established by `phase1_asr/schemas.py`
and `phase2_absa/schemas.py`. Keeping this versioned and validated means
Phase 4 can `InsightsResult.model_validate_json(...)` without importing
transformers/torch itself.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class AspectHighlight(BaseModel):
    """At-a-glance rollup for a single aspect, built from Phase 2's AspectSummary."""

    aspect: str
    sentiment_label: str = Field(..., description="'POSITIVE' / 'NEGATIVE' / 'MIXED'")
    mention_count: int
    net_polarity: float = Field(..., ge=-1.0, le=1.0)
    example_quote: str = Field(
        "", description="The highest-confidence transcript segment mentioning this aspect"
    )


class InsightsResult(BaseModel):
    """Full Phase 3 output for a single transcript + ABSA pair."""

    schema_version: str = "1.0"
    source_transcript_path: str
    source_absa_path: str
    audio_path: str
    audio_duration_sec: float
    detected_language: str

    executive_summary: str = Field(..., description="Abstractive summary of the full transcript")
    summarization_model: str

    overall_sentiment: str = Field(..., description="'POSITIVE' / 'NEGATIVE' / 'MIXED' / 'NEUTRAL'")
    aspect_highlights: List[AspectHighlight]
    top_positive_aspect: Optional[str] = None
    top_negative_aspect: Optional[str] = None
    action_items: List[str] = Field(
        default_factory=list, description="Rule-based follow-ups derived from negative aspects"
    )

    processing_time_sec: float

    def to_json_file(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2))

    @classmethod
    def from_json_file(cls, path: str) -> "InsightsResult":
        with open(path, "r", encoding="utf-8") as f:
            return cls.model_validate_json(f.read())
