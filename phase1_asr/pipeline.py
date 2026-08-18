"""
AudioToTranscriptPipeline: the single entry point for Phase 1.

Usage (Python / notebook):
    from phase1_asr import AudioToTranscriptPipeline, PipelineConfig
    pipeline = AudioToTranscriptPipeline(PipelineConfig())
    result = pipeline.run("data/sample_audio/meeting.wav")
    result.to_json_file("output/meeting_transcript.json")

Usage (CLI):
    python -m phase1_asr.pipeline --audio data/sample_audio/meeting.wav --model small
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .audio_processor import AudioProcessor
from .asr_engine import FasterWhisperASR
from .config import ASRConfig, AudioConfig, PipelineConfig, resolve_device
from .logging_config import get_logger
from .schemas import TranscriptionResult

logger = get_logger(__name__)


class AudioToTranscriptPipeline:
    """Orchestrates AudioProcessor -> FasterWhisperASR -> TranscriptionResult."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.audio_processor = AudioProcessor(self.config.audio)
        # Model load happens once here and is reused across .run() calls
        # (important for Streamlit later: load in st.cache_resource, not per-request).
        self.asr_engine = FasterWhisperASR(self.config.asr)

    def run(self, audio_path: str | Path) -> TranscriptionResult:
        audio_path = Path(audio_path)
        pipeline_t0 = time.perf_counter()

        chunks, original_duration_sec = self.audio_processor.run(audio_path)
        segments, language, language_prob, asr_elapsed = self.asr_engine.transcribe(chunks)

        total_elapsed = time.perf_counter() - pipeline_t0
        rtf = round(total_elapsed / original_duration_sec, 4) if original_duration_sec > 0 else 0.0

        result = TranscriptionResult(
            audio_path=str(audio_path),
            audio_duration_sec=round(original_duration_sec, 3),
            detected_language=language,
            language_probability=round(language_prob, 4),
            segments=segments,
            model_info=self.asr_engine.model_info(),
            processing_time_sec=round(total_elapsed, 3),
            real_time_factor=rtf,
        )

        logger.info(
            "Pipeline done: %s | duration=%.1fs | segments=%d | lang=%s (%.2f) | "
            "processing=%.1fs | RTF=%.3fx (%s than realtime)",
            audio_path.name, result.audio_duration_sec, len(result.segments),
            result.detected_language, result.language_probability,
            result.processing_time_sec, result.real_time_factor,
            "faster" if rtf < 1.0 else "slower",
        )
        return result

    def run_and_save(self, audio_path: str | Path, output_name: str | None = None) -> Path:
        """Convenience: run() + persist JSON to config.output_dir. Returns the saved path."""
        result = self.run(audio_path)
        out_name = output_name or (Path(audio_path).stem + "_transcript.json")
        out_path = Path(self.config.output_dir) / out_name
        result.to_json_file(str(out_path))
        logger.info("Saved transcript JSON -> %s", out_path)
        return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1: Audio ingestion + timestamped Faster-Whisper transcription."
    )
    parser.add_argument("--audio", required=True, help="Path to input WAV/MP3/M4A/FLAC file.")
    parser.add_argument("--model", default="small", help="Whisper model size (tiny/base/small/medium/large-v3/distil-large-v3).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
                         help="Requested device (ASR itself always runs on cpu/cuda; see config.py).")
    parser.add_argument("--language", default=None, help="Force a language code (e.g. 'en'); default = auto-detect.")
    parser.add_argument("--output-dir", default="output", help="Directory to write the transcript JSON to.")
    parser.add_argument("--no-word-timestamps", action="store_true", help="Disable word-level timestamps (faster).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    asr_config = ASRConfig(
        model_size=args.model,
        device=args.device,
        language=args.language,
        word_timestamps=not args.no_word_timestamps,
    )
    pipeline_config = PipelineConfig(
        audio=AudioConfig(),
        asr=asr_config,
        output_dir=Path(args.output_dir),
    )

    diag = resolve_device(args.device)
    logger.info("Device resolution: %s", diag)

    pipeline = AudioToTranscriptPipeline(pipeline_config)
    out_path = pipeline.run_and_save(args.audio)
    print(f"\nTranscript written to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
