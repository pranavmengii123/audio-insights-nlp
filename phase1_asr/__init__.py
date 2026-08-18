"""
phase1_asr
==========
Audio ingestion + timestamped ASR layer for the Real-Time Multimodal
Audio-to-Insights Intelligence Pipeline.

Public API:
    - AudioProcessor      : loads/normalizes/chunks raw audio
    - FasterWhisperASR     : wraps faster-whisper (CTranslate2) for transcription
    - AudioToTranscriptPipeline : end-to-end orchestrator (audio path -> TranscriptionResult)
    - ASRConfig, AudioConfig    : typed configuration objects
    - TranscriptionResult, TranscriptSegment, WordTiming : output schemas (Phase 2 contract)

Lazy-loaded classes -- read before adding a new top-level import here:
------------------------------------------------------------------------
`AudioProcessor` needs `pydub`, and `FasterWhisperASR` / `AudioToTranscriptPipeline`
need `faster_whisper`. Both used to be imported eagerly at the top of this
file, which meant *anything* that imports `phase1_asr` -- including
`phase2_absa` and `phase3_summary` (which only need the `TranscriptionResult`
Pydantic schema below to deserialize a JSON file someone else already
produced) and `phase4_dashboard` (a pure JSON viewer, never touches audio)
-- was forced to have `pydub` and `faster_whisper` installed too, even
though none of them do any ASR themselves. That's what caused
`ModuleNotFoundError: No module named 'faster_whisper'` when running
Phase 4's Streamlit dashboard.

`__getattr__` below (PEP 562) defers importing `audio_processor.py` /
`asr_engine.py` / `pipeline.py` until something actually accesses
`AudioProcessor` / `FasterWhisperASR` / `AudioToTranscriptPipeline` --
so `from phase1_asr.schemas import TranscriptionResult` (or
`from phase1_asr import TranscriptionResult`) only ever needs `pydantic`,
while `phase1_demo.ipynb` (which does use those classes) still works
exactly as before, pulling in `pydub`/`faster_whisper` at the point of use.
"""

from __future__ import annotations

from .config import ASRConfig, AudioConfig, PipelineConfig, resolve_device
from .schemas import TranscriptSegment, TranscriptionResult, WordTiming

__all__ = [
    "ASRConfig",
    "AudioConfig",
    "PipelineConfig",
    "resolve_device",
    "TranscriptSegment",
    "TranscriptionResult",
    "WordTiming",
    "AudioProcessor",
    "FasterWhisperASR",
    "AudioToTranscriptPipeline",
]

__version__ = "0.1.0"


def __getattr__(name: str):
    """PEP 562 lazy attribute access -- see module docstring."""
    if name == "AudioProcessor":
        from .audio_processor import AudioProcessor
        return AudioProcessor
    if name == "FasterWhisperASR":
        from .asr_engine import FasterWhisperASR
        return FasterWhisperASR
    if name == "AudioToTranscriptPipeline":
        from .pipeline import AudioToTranscriptPipeline
        return AudioToTranscriptPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
