"""
phase3_summary
==============
Summarization + structured insights layer for the Real-Time Multimodal
Audio-to-Insights Intelligence Pipeline.

Consumes the `TranscriptionResult` JSON from Phase 1 (`phase1_asr`) and the
`ABSAResult` JSON from Phase 2 (`phase2_absa`) and produces an executive
summary plus rolled-up, at-a-glance aspect highlights and action items --
this is the Phase 3 -> Phase 4 (dashboard) contract.

Two-part design (mirrors Phase 2's extractor/engine split):
    1. SummarizerEngine : abstractive summarization of the full transcript
                           text via a HuggingFace transformers pipeline
                           (runs on MPS on Apple Silicon via
                           `phase1_asr.config.resolve_device`).
    2. InsightBuilder    : rule-based aggregation over Phase 2's aspect
                            summary into highlights / top aspects / action
                            items. Zero-cost, deterministic, no model needed.

Public API:
    - SummarizerEngine            : transformer-based abstractive summarization
    - InsightBuilder               : rule-based aspect highlight/action-item builder
    - InsightsPipeline             : end-to-end orchestrator (transcript+ABSA JSON -> InsightsResult)
    - SummaryConfig, PipelineConfig : typed configuration objects
    - InsightsResult, AspectHighlight : output schemas (Phase 4 contract)
"""

from .config import SummaryConfig, PipelineConfig
from .schemas import InsightsResult, AspectHighlight
from .summarizer import SummarizerEngine
from .insight_builder import InsightBuilder
from .pipeline import InsightsPipeline

__all__ = [
    "SummaryConfig",
    "PipelineConfig",
    "InsightsResult",
    "AspectHighlight",
    "SummarizerEngine",
    "InsightBuilder",
    "InsightsPipeline",
]

__version__ = "0.1.0"
