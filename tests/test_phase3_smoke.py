"""
Smoke tests for Phase 3 -- these validate the rule-based InsightBuilder and
schema wiring only, WITHOUT loading the transformers summarization model (no
network/model download needed, so this runs fast in CI). Summarization
itself (`SummarizerEngine`) requires `transformers`/`torch` and a model
download, and is exercised interactively via `phase3_demo.ipynb` instead.

Run with:  pytest tests/test_phase3_smoke.py -v
"""

from __future__ import annotations

from phase2_absa.schemas import ABSAResult, AspectMention, AspectSummary
from phase3_summary.insight_builder import InsightBuilder


def _mention(aspect: str, label: str, score: float, context: str = "some segment text") -> AspectMention:
    return AspectMention(
        aspect=aspect,
        trigger_phrase=aspect,
        segment_id=0,
        segment_start=0.0,
        segment_end=1.0,
        context_text=context,
        sentiment_label=label,
        sentiment_score=score,
    )


def _absa(aspects, aspect_summary) -> ABSAResult:
    return ABSAResult(
        source_transcript_path="output/x_transcript.json",
        audio_path="data/x.wav",
        audio_duration_sec=10.0,
        detected_language="en",
        aspects=aspects,
        aspect_summary=aspect_summary,
        sentiment_model="distilbert-base-uncased-finetuned-sst-2-english",
        processing_time_sec=0.1,
    )


def test_aspect_highlights_sorted_by_mention_count_and_picks_real_quote():
    aspects = [
        _mention("pricing", "POSITIVE", 0.90, context="pricing seems fair"),
        _mention("pricing", "POSITIVE", 0.95, context="the price is great value"),
        _mention("support", "NEGATIVE", 0.99, context="support was slow"),
    ]
    summary = {
        "pricing": AspectSummary(
            aspect="pricing", mention_count=2, positive_count=2, negative_count=0,
            neutral_count=0, avg_sentiment_score=0.925, net_polarity=1.0,
        ),
        "support": AspectSummary(
            aspect="support", mention_count=1, positive_count=0, negative_count=1,
            neutral_count=0, avg_sentiment_score=0.99, net_polarity=-1.0,
        ),
    }
    highlights = InsightBuilder.build_aspect_highlights(_absa(aspects, summary))

    assert highlights[0].aspect == "pricing"  # 2 mentions beats 1
    assert highlights[0].sentiment_label == "POSITIVE"
    assert highlights[0].example_quote == "the price is great value"  # highest-confidence mention


def test_top_positive_and_negative_aspect():
    aspects = [_mention("pricing", "POSITIVE", 0.9), _mention("support", "NEGATIVE", 0.9)]
    summary = {
        "pricing": AspectSummary(
            aspect="pricing", mention_count=1, positive_count=1, negative_count=0,
            neutral_count=0, avg_sentiment_score=0.9, net_polarity=1.0,
        ),
        "support": AspectSummary(
            aspect="support", mention_count=1, positive_count=0, negative_count=1,
            neutral_count=0, avg_sentiment_score=0.9, net_polarity=-1.0,
        ),
    }
    highlights = InsightBuilder.build_aspect_highlights(_absa(aspects, summary))

    assert InsightBuilder.top_positive_aspect(highlights) == "pricing"
    assert InsightBuilder.top_negative_aspect(highlights) == "support"


def test_top_positive_aspect_is_none_when_nothing_positive():
    aspects = [_mention("support", "NEGATIVE", 0.9)]
    summary = {
        "support": AspectSummary(
            aspect="support", mention_count=1, positive_count=0, negative_count=1,
            neutral_count=0, avg_sentiment_score=0.9, net_polarity=-1.0,
        ),
    }
    highlights = InsightBuilder.build_aspect_highlights(_absa(aspects, summary))
    assert InsightBuilder.top_positive_aspect(highlights) is None


def test_overall_sentiment_buckets():
    positive = _absa(
        [_mention("a", "POSITIVE", 0.9)] * 3,
        {"a": AspectSummary(aspect="a", mention_count=3, positive_count=3, negative_count=0,
                             neutral_count=0, avg_sentiment_score=0.9, net_polarity=1.0)},
    )
    assert InsightBuilder.overall_sentiment(positive) == "POSITIVE"

    negative = _absa(
        [_mention("a", "NEGATIVE", 0.9)] * 3,
        {"a": AspectSummary(aspect="a", mention_count=3, positive_count=0, negative_count=3,
                             neutral_count=0, avg_sentiment_score=0.9, net_polarity=-1.0)},
    )
    assert InsightBuilder.overall_sentiment(negative) == "NEGATIVE"

    mixed = _absa(
        [_mention("a", "POSITIVE", 0.9), _mention("b", "NEGATIVE", 0.9)],
        {
            "a": AspectSummary(aspect="a", mention_count=1, positive_count=1, negative_count=0,
                                neutral_count=0, avg_sentiment_score=0.9, net_polarity=1.0),
            "b": AspectSummary(aspect="b", mention_count=1, positive_count=0, negative_count=1,
                                neutral_count=0, avg_sentiment_score=0.9, net_polarity=-1.0),
        },
    )
    assert InsightBuilder.overall_sentiment(mixed) == "MIXED"

    empty = _absa([], {})
    assert InsightBuilder.overall_sentiment(empty) == "NEUTRAL"


def test_action_items_only_from_negative_aspects_and_capped():
    aspects = [_mention(f"aspect{i}", "NEGATIVE", 0.9) for i in range(7)]
    summary = {
        f"aspect{i}": AspectSummary(
            aspect=f"aspect{i}", mention_count=1, positive_count=0, negative_count=1,
            neutral_count=0, avg_sentiment_score=0.9, net_polarity=-1.0,
        )
        for i in range(7)
    }
    highlights = InsightBuilder.build_aspect_highlights(_absa(aspects, summary))
    items = InsightBuilder.build_action_items(highlights, max_items=5)
    assert len(items) == 5


def test_action_items_empty_when_no_negative_aspects():
    aspects = [_mention("pricing", "POSITIVE", 0.9)]
    summary = {
        "pricing": AspectSummary(
            aspect="pricing", mention_count=1, positive_count=1, negative_count=0,
            neutral_count=0, avg_sentiment_score=0.9, net_polarity=1.0,
        ),
    }
    highlights = InsightBuilder.build_aspect_highlights(_absa(aspects, summary))
    assert InsightBuilder.build_action_items(highlights) == []
