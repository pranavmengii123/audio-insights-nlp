"""
InsightsPipeline: the single entry point for Phase 3.

Usage (Python / notebook):
    from phase3_summary import InsightsPipeline, PipelineConfig
    pipeline = InsightsPipeline(PipelineConfig())
    result = pipeline.run(
        "output/meeting_demo_transcript.json",
        "output/meeting_demo_absa.json",
    )
    result.to_json_file("output/meeting_demo_insights.json")

Usage (CLI):
    python -m phase3_summary.pipeline \\
        --transcript output/meeting_demo_transcript.json \\
        --absa output/meeting_demo_absa.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from phase1_asr.logging_config import get_logger
from phase1_asr.schemas import TranscriptionResult
from phase2_absa.schemas import ABSAResult

from .config import PipelineConfig, SummaryConfig
from .insight_builder import InsightBuilder
from .schemas import InsightsResult
from .summarizer import SummarizerEngine

logger = get_logger(__name__)


class InsightsPipeline:
    """Orchestrates TranscriptionResult + ABSAResult -> SummarizerEngine + InsightBuilder -> InsightsResult."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        # Model load happens once here and is reused across .run() calls,
        # same rationale as Phase 1/2's engines.
        self.summarizer = SummarizerEngine(self.config.summary)

    def run(self, transcript_path: str | Path, absa_path: str | Path) -> InsightsResult:
        transcript_path = Path(transcript_path)
        absa_path = Path(absa_path)
        pipeline_t0 = time.perf_counter()

        transcript = TranscriptionResult.from_json_file(str(transcript_path))
        absa = ABSAResult.from_json_file(str(absa_path))

        if transcript.audio_path != absa.audio_path:
            logger.warning(
                "Transcript audio_path (%s) != ABSA audio_path (%s) -- "
                "are these from the same recording?",
                transcript.audio_path, absa.audio_path,
            )

        executive_summary = self.summarizer.summarize(transcript.full_text)

        highlights = InsightBuilder.build_aspect_highlights(absa)
        overall_sentiment = InsightBuilder.overall_sentiment(absa)
        top_positive = InsightBuilder.top_positive_aspect(highlights)
        top_negative = InsightBuilder.top_negative_aspect(highlights)
        action_items = InsightBuilder.build_action_items(
            highlights, self.config.summary.max_action_items
        )

        total_elapsed = time.perf_counter() - pipeline_t0

        result = InsightsResult(
            source_transcript_path=str(transcript_path),
            source_absa_path=str(absa_path),
            audio_path=transcript.audio_path,
            audio_duration_sec=transcript.audio_duration_sec,
            detected_language=transcript.detected_language,
            executive_summary=executive_summary,
            summarization_model=self.config.summary.model_name,
            overall_sentiment=overall_sentiment,
            aspect_highlights=highlights,
            top_positive_aspect=top_positive,
            top_negative_aspect=top_negative,
            action_items=action_items,
            processing_time_sec=round(total_elapsed, 3),
        )

        logger.info(
            "Phase 3 done: %s + %s | overall=%s | %d aspect highlight(s) | "
            "%d action item(s) | processing=%.2fs",
            transcript_path.name, absa_path.name, overall_sentiment,
            len(highlights), len(action_items), result.processing_time_sec,
        )
        return result

    def run_and_save(
        self,
        transcript_path: str | Path,
        absa_path: str | Path,
        output_name: str | None = None,
    ) -> Path:
        """Convenience: run() + persist JSON to config.output_dir. Returns the saved path."""
        result = self.run(transcript_path, absa_path)
        out_name = output_name or (
            Path(transcript_path).stem.replace("_transcript", "") + "_insights.json"
        )
        out_path = Path(self.config.output_dir) / out_name
        result.to_json_file(str(out_path))
        logger.info("Saved insights JSON -> %s", out_path)
        return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 3: Summarization + structured insights over a Phase 1 "
        "transcript and a Phase 2 ABSA result."
    )
    parser.add_argument("--transcript", required=True, help="Path to a Phase 1 transcript JSON file.")
    parser.add_argument("--absa", required=True, help="Path to a Phase 2 ABSA JSON file.")
    parser.add_argument("--output-dir", default="output", help="Directory to write the insights JSON to.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    pipeline_config = PipelineConfig(
        summary=SummaryConfig(device=args.device),
        output_dir=Path(args.output_dir),
    )

    pipeline = InsightsPipeline(pipeline_config)
    out_path = pipeline.run_and_save(args.transcript, args.absa)
    print(f"\nInsights written to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
