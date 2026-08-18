"""
InsightBuilder: rule-based aggregation over Phase 2's ABSAResult into
human-readable highlights, top aspects, and action items -- no model, no
network call, runs in microseconds.

Mirrors `phase2_absa/aspect_extractor.py`'s "simple + swappable first"
philosophy: this rule-based pass is what makes Phase 3 usable end-to-end
today. A later version could replace the highlight-ranking / action-item
heuristics with a small instruction-tuned model without touching
`SummarizerEngine` or `InsightsPipeline` -- this module only needs to keep
producing `list[AspectHighlight]`.
"""

from __future__ import annotations

from typing import List, Optional

from phase2_absa.schemas import ABSAResult

from .schemas import AspectHighlight


class InsightBuilder:
    """Builds structured, at-a-glance highlights from a Phase 2 ABSAResult."""

    @staticmethod
    def build_aspect_highlights(absa: ABSAResult) -> List[AspectHighlight]:
        highlights: List[AspectHighlight] = []
        for aspect_name, summary in absa.aspect_summary.items():
            if summary.net_polarity > 0:
                label = "POSITIVE"
            elif summary.net_polarity < 0:
                label = "NEGATIVE"
            else:
                label = "MIXED"
            highlights.append(
                AspectHighlight(
                    aspect=aspect_name,
                    sentiment_label=label,
                    mention_count=summary.mention_count,
                    net_polarity=summary.net_polarity,
                    example_quote=InsightBuilder._best_example_quote(absa, aspect_name),
                )
            )
        # Most-discussed aspects first; ties broken by strength of polarity.
        highlights.sort(key=lambda h: (-h.mention_count, -abs(h.net_polarity)))
        return highlights

    @staticmethod
    def _best_example_quote(absa: ABSAResult, aspect_name: str) -> str:
        """Picks the source segment text from the highest-confidence mention of this aspect."""
        candidates = [m for m in absa.aspects if m.aspect == aspect_name]
        if not candidates:
            return ""
        best = max(candidates, key=lambda m: m.sentiment_score)
        return best.context_text.strip()

    @staticmethod
    def top_positive_aspect(highlights: List[AspectHighlight]) -> Optional[str]:
        positives = [h for h in highlights if h.net_polarity > 0]
        if not positives:
            return None
        return max(positives, key=lambda h: (h.net_polarity, h.mention_count)).aspect

    @staticmethod
    def top_negative_aspect(highlights: List[AspectHighlight]) -> Optional[str]:
        negatives = [h for h in highlights if h.net_polarity < 0]
        if not negatives:
            return None
        return min(negatives, key=lambda h: (h.net_polarity, -h.mention_count)).aspect

    @staticmethod
    def overall_sentiment(absa: ABSAResult) -> str:
        """Buckets `ABSAResult.overall_positive_ratio` into a single label."""
        if not absa.aspects:
            return "NEUTRAL"
        ratio = absa.overall_positive_ratio
        if ratio >= 0.66:
            return "POSITIVE"
        if ratio <= 0.34:
            return "NEGATIVE"
        return "MIXED"

    @staticmethod
    def build_action_items(highlights: List[AspectHighlight], max_items: int = 5) -> List[str]:
        """One follow-up line per negative aspect, worst-first, capped at `max_items`."""
        negatives = sorted(
            (h for h in highlights if h.net_polarity < 0),
            key=lambda h: (h.net_polarity, -h.mention_count),
        )
        items = []
        for h in negatives[:max_items]:
            quote = f' (e.g. "{h.example_quote}")' if h.example_quote else ""
            items.append(
                f"Follow up on {h.aspect.replace('_', ' ')} -- flagged negative in "
                f"{h.mention_count} mention(s){quote}."
            )
        return items
