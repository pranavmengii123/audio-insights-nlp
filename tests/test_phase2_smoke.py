"""
Smoke tests for Phase 2 -- these validate the lexicon-based AspectExtractor
and schema wiring only, WITHOUT loading the transformers sentiment model
(no network/model download needed, so this runs fast in CI). Sentiment
scoring itself (`SentimentEngine`) requires `transformers`/`torch` and a
model download, and is exercised interactively via `phase2_demo.ipynb`
instead.

Run with:  pytest tests/test_phase2_smoke.py -v
"""

from __future__ import annotations

from phase2_absa.aspect_extractor import AspectExtractor
from phase2_absa.config import ABSAConfig, DEFAULT_ASPECT_LEXICON
from phase2_absa.schemas import AspectMention, AspectSummary


def test_default_lexicon_has_no_empty_entries():
    for aspect, phrases in DEFAULT_ASPECT_LEXICON.items():
        assert phrases, f"aspect '{aspect}' has no trigger phrases"


def test_extractor_finds_known_aspect():
    extractor = AspectExtractor(ABSAConfig())
    candidates = extractor.extract(
        "However, I have to say the customer support experience has been frustrating."
    )
    aspects = {c.aspect for c in candidates}
    assert "customer_support" in aspects


def test_extractor_prefers_longer_overlapping_phrase():
    # "response times" (customer_support) should win over any shorter
    # accidental substring match -- also asserts no duplicate/overlapping hits.
    extractor = AspectExtractor(ABSAConfig())
    candidates = extractor.extract("Response times average over 3 days.")
    matched_phrases = [c.trigger_phrase for c in candidates]
    assert "response times" in matched_phrases
    # no two candidates should overlap in char span
    spans = sorted((c.char_start, c.char_end) for c in candidates)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 <= s2


def test_extractor_returns_nothing_for_irrelevant_text():
    extractor = AspectExtractor(ABSAConfig())
    candidates = extractor.extract("The weather today is sunny and warm.")
    assert candidates == []


def test_extractor_is_case_insensitive_by_default():
    extractor = AspectExtractor(ABSAConfig())
    candidates = extractor.extract("PRICING has been a concern for some customers.")
    assert any(c.aspect == "pricing" for c in candidates)


def test_aspect_mention_polarity_property():
    mention = AspectMention(
        aspect="pricing",
        trigger_phrase="pricing",
        segment_id=0,
        segment_start=0.0,
        segment_end=1.0,
        context_text="pricing is great",
        sentiment_label="POSITIVE",
        sentiment_score=0.98,
    )
    assert mention.polarity == 1


def test_aspect_summary_schema_roundtrip():
    summary = AspectSummary(
        aspect="pricing",
        mention_count=2,
        positive_count=1,
        negative_count=1,
        neutral_count=0,
        avg_sentiment_score=0.75,
        net_polarity=0.0,
    )
    assert summary.mention_count == summary.positive_count + summary.negative_count + summary.neutral_count
