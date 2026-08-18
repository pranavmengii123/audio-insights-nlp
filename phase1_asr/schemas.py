"""
Output schemas for Phase 1.

These Pydantic models are the CONTRACT between Phase 1 (ASR) and Phase 2
(ABSA) / Phase 3 (Summarization). Keeping this as a versioned, validated
schema (rather than ad-hoc dicts) means the ABSA layer can `TranscriptionResult
.model_validate_json(...)` the Phase 1 output without ever importing
faster-whisper itself -- clean separation of concerns.
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class WordTiming(BaseModel):
    """Single word-level timestamp, used for fine-grained aspect alignment in Phase 2."""

    word: str
    start: float = Field(..., description="Seconds from start of audio")
    end: float
    probability: float = Field(..., ge=0.0, le=1.0)


class TranscriptSegment(BaseModel):
    """One ASR segment (roughly a sentence/utterance chunk)."""

    id: int
    start: float = Field(..., description="Segment start time, seconds")
    end: float = Field(..., description="Segment end time, seconds")
    text: str
    avg_logprob: float = Field(..., description="Mean log-probability; lower = less confident")
    no_speech_prob: float = Field(..., ge=0.0, le=1.0, description="P(this segment is silence/noise)")
    compression_ratio: float = Field(..., description="Text compression ratio; very high values flag repetition loops")
    words: List[WordTiming] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    @property
    def is_low_confidence(self) -> bool:
        """Heuristic flag Phase 2/4 can use to visually mark uncertain transcript spans."""
        return self.avg_logprob < -1.0 or self.no_speech_prob > 0.6


class ModelInfo(BaseModel):
    engine: str = "faster-whisper"
    model_size: str
    compute_type: str
    device: str


class TranscriptionResult(BaseModel):
    """Full Phase 1 output for a single audio file."""

    schema_version: str = "1.0"
    audio_path: str
    audio_duration_sec: float
    detected_language: str
    language_probability: float = Field(..., ge=0.0, le=1.0)
    segments: List[TranscriptSegment]
    model_info: ModelInfo
    processing_time_sec: float
    real_time_factor: float = Field(
        ..., description="processing_time_sec / audio_duration_sec; <1.0 = faster than realtime"
    )

    @property
    def full_text(self) -> str:
        return " ".join(seg.text.strip() for seg in self.segments).strip()

    def to_json_file(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2))

    @classmethod
    def from_json_file(cls, path: str) -> "TranscriptionResult":
        with open(path, "r", encoding="utf-8") as f:
            return cls.model_validate_json(f.read())
