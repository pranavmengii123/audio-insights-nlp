"""
Smoke tests for Phase 4 -- these validate the rule-based data_loader
(discovery + loading of Phase 1/2/3 JSON output) only, WITHOUT importing
`streamlit` (no browser/GUI needed, so this runs fast in CI). The actual UI
(`app.py`) is exercised interactively via `streamlit run phase4_dashboard/app.py`.

Run with:  pytest tests/test_phase4_smoke.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from phase1_asr.schemas import ModelInfo, TranscriptionResult, TranscriptSegment
from phase2_absa.schemas import ABSAResult, AspectMention, AspectSummary
from phase3_summary.schemas import AspectHighlight, InsightsResult
from phase4_dashboard.data_loader import discover_recordings, load_recording, segment_aspect_map


def _write_transcript(output_dir: Path, stem: str) -> None:
    result = TranscriptionResult(
        audio_path=f"data/{stem}.wav",
        audio_duration_sec=5.0,
        detected_language="en",
        language_probability=0.99,
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.0, text="Hello there.",
                avg_logprob=-0.1, no_speech_prob=0.01, compression_ratio=1.0,
            ),
            TranscriptSegment(
                id=1, start=2.0, end=5.0, text="Pricing is great.",
                avg_logprob=-0.1, no_speech_prob=0.01, compression_ratio=1.0,
            ),
        ],
        model_info=ModelInfo(model_size="small", compute_type="int8", device="cpu"),
        processing_time_sec=1.0,
        real_time_factor=0.2,
    )
    result.to_json_file(str(output_dir / f"{stem}_transcript.json"))


def _write_absa(output_dir: Path, stem: str) -> None:
    result = ABSAResult(
        source_transcript_path=str(output_dir / f"{stem}_transcript.json"),
        audio_path=f"data/{stem}.wav",
        audio_duration_sec=5.0,
        detected_language="en",
        aspects=[
            AspectMention(
                aspect="pricing", trigger_phrase="pricing", segment_id=1,
                segment_start=2.0, segment_end=5.0, context_text="Pricing is great.",
                sentiment_label="POSITIVE", sentiment_score=0.95,
            ),
        ],
        aspect_summary={
            "pricing": AspectSummary(
                aspect="pricing", mention_count=1, positive_count=1, negative_count=0,
                neutral_count=0, avg_sentiment_score=0.95, net_polarity=1.0,
            ),
        },
        sentiment_model="m",
        processing_time_sec=0.5,
    )
    result.to_json_file(str(output_dir / f"{stem}_absa.json"))


def _write_insights(output_dir: Path, stem: str) -> None:
    result = InsightsResult(
        source_transcript_path=str(output_dir / f"{stem}_transcript.json"),
        source_absa_path=str(output_dir / f"{stem}_absa.json"),
        audio_path=f"data/{stem}.wav",
        audio_duration_sec=5.0,
        detected_language="en",
        executive_summary="Short call about pricing.",
        summarization_model="m",
        overall_sentiment="POSITIVE",
        aspect_highlights=[
            AspectHighlight(
                aspect="pricing", sentiment_label="POSITIVE", mention_count=1,
                net_polarity=1.0, example_quote="Pricing is great.",
            ),
        ],
        top_positive_aspect="pricing",
        top_negative_aspect=None,
        action_items=[],
        processing_time_sec=0.2,
    )
    result.to_json_file(str(output_dir / f"{stem}_insights.json"))


def test_discover_recordings_finds_transcript_stems(tmp_path: Path):
    _write_transcript(tmp_path, "call_a")
    _write_transcript(tmp_path, "call_b")
    assert set(discover_recordings(tmp_path)) == {"call_a", "call_b"}


def test_discover_recordings_missing_dir_returns_empty_list(tmp_path: Path):
    assert discover_recordings(tmp_path / "does_not_exist") == []


def test_load_recording_transcript_only(tmp_path: Path):
    _write_transcript(tmp_path, "call_a")
    bundle = load_recording("call_a", tmp_path)
    assert bundle.absa is None
    assert bundle.insights is None
    assert bundle.phases_complete == 1
    assert len(bundle.transcript.segments) == 2


def test_load_recording_all_three_phases(tmp_path: Path):
    _write_transcript(tmp_path, "call_a")
    _write_absa(tmp_path, "call_a")
    _write_insights(tmp_path, "call_a")
    bundle = load_recording("call_a", tmp_path)
    assert bundle.phases_complete == 3
    assert bundle.insights.overall_sentiment == "POSITIVE"


def test_load_recording_missing_transcript_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_recording("nope", tmp_path)


def test_segment_aspect_map_groups_by_segment_id(tmp_path: Path):
    _write_transcript(tmp_path, "call_a")
    _write_absa(tmp_path, "call_a")
    bundle = load_recording("call_a", tmp_path)
    mapping = segment_aspect_map(bundle.absa)
    assert 1 in mapping and 0 not in mapping
    assert mapping[1][0].aspect == "pricing"
