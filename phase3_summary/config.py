"""
Typed configuration for Phase 3 (Summarization + Insights).

Reuses `phase1_asr.config.resolve_device` the same way `phase2_absa/config.py`
does -- the summarization model is a plain PyTorch/transformers model, so it
genuinely benefits from device="mps" on Apple Silicon, exactly like Phase 2's
sentiment model. See `phase1_asr/config.py` for the full CPU/MPS rationale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Reuse Phase 1's device-resolution logic so every phase's transformer
# models stay resolved consistently from one place.
from phase1_asr.config import resolve_device  # noqa: F401  (re-exported for convenience)


@dataclass(frozen=True)
class SummaryConfig:
    """Controls the abstractive summarization model."""

    # distilbart-cnn-12-6: a distilled BART fine-tuned on CNN/DailyMail
    # (~306M params) -- picked for the same reason Phase 2 picked
    # distilbert-sst2: small enough to load fast and run on CPU/MPS for a
    # local demo, no new pip dependency (uses the `transformers` already
    # required by Phase 2). Swap for facebook/bart-large-cnn or a
    # long-document model later without touching the rest of the
    # pipeline -- `SummarizerEngine` is the only thing that needs to change.
    model_name: str = "sshleifer/distilbart-cnn-12-6"
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "mps"

    # transformers' summarization pipeline min/max_length knobs (in tokens,
    # roughly words). Kept modest since our transcripts are short
    # meeting/call clips, not long documents.
    max_summary_tokens: int = 130
    min_summary_tokens: int = 30
    do_sample: bool = False
    num_beams: int = 4  # beam search width; ignored when do_sample=True

    # BART's positional embeddings cap input at 1024 tokens. Very long
    # transcripts are chunked by (whitespace) word count as a cheap proxy
    # for token count, summarized per-chunk, then reduced with one more
    # summarization pass -- see `summarizer.py`.
    approx_words_per_chunk: int = 650

    # InsightBuilder: cap on how many negative-aspect action items to surface.
    max_action_items: int = 5


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level Phase 3 pipeline configuration."""

    summary: SummaryConfig = field(default_factory=SummaryConfig)
    output_dir: Path = Path("output")
    log_level: str = "INFO"

    def __post_init__(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
