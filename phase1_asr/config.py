"""
Typed configuration for Phase 1 (Audio Ingestion + ASR).

IMPORTANT ARCHITECTURAL NOTE — read before changing `device` defaults:
------------------------------------------------------------------------
faster-whisper is a CTranslate2 inference engine, NOT raw PyTorch. As of
CTranslate2's current release line, its supported compute backends are
CPU and CUDA. There is NO Metal/MPS backend in CTranslate2, so setting
device="mps" for FasterWhisperASR will raise at model load time -- this
is a hard limitation of the C++ inference library, not a bug in this code.

What this means concretely on Apple Silicon:
    - ASR (Phase 1)              -> runs on CPU, compute_type="int8"
                                     (CTranslate2's CPU kernels use Apple's
                                     Accelerate/vecLib + int8 quantization,
                                     so it is still fast -- typically
                                     2-4x realtime on M-series chips for
                                     the "small"/"medium" models).
    - ABSA + Summarization (Phase 2/3) -> these ARE plain PyTorch
                                     transformer models, so `device="mps"`
                                     genuinely accelerates them via
                                     torch.backends.mps.

`resolve_device()` below encodes this split so callers get a sane device
per-library automatically instead of hardcoding it in multiple places.

If true GPU-accelerated Whisper inference on Apple Silicon becomes a hard
requirement later, the alternative engines are `mlx-whisper` (Apple MLX,
native Metal) or `whisper.cpp` (Metal backend) -- both are drop-in
replacements at the ASR-engine boundary (`FasterWhisperASR`'s interface)
and can be swapped in without touching Phase 2/3/4.
"""

from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

try:
    import torch
except ImportError:  # torch is optional for Phase 1 alone (ASR doesn't need it)
    torch = None  # type: ignore


DeviceLiteral = Literal["cpu", "cuda", "mps", "auto"]
ComputeType = Literal["int8", "int8_float16", "float16", "float32"]


def resolve_device(requested: DeviceLiteral = "auto") -> dict:
    """
    Resolve the *actual* device to use per-library, given a high-level request.

    Returns a dict:
        {
            "asr_device": "cpu",          # always cpu/cuda -- CTranslate2 constraint
            "asr_compute_type": "int8",
            "torch_device": "mps"|"cuda"|"cpu",  # for Phase 2/3 transformer models
        }
    """
    has_cuda = bool(torch and torch.cuda.is_available())
    has_mps = bool(torch and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    # --- ASR (CTranslate2): CPU or CUDA only, never MPS ---
    if requested == "cuda" and has_cuda:
        asr_device, asr_compute_type = "cuda", "float16"
    else:
        asr_device, asr_compute_type = "cpu", "int8"

    # --- Downstream PyTorch models (Phase 2/3): mps > cuda > cpu ---
    if requested in ("mps", "auto") and has_mps:
        torch_device = "mps"
    elif requested in ("cuda", "auto") and has_cuda:
        torch_device = "cuda"
    else:
        torch_device = "cpu"

    return {
        "asr_device": asr_device,
        "asr_compute_type": asr_compute_type,
        "torch_device": torch_device,
        "has_mps": has_mps,
        "has_cuda": has_cuda,
    }


@dataclass(frozen=True)
class AudioConfig:
    """Controls audio loading/normalization/chunking behaviour."""

    target_sample_rate: int = 16_000          # Whisper's native training SR
    target_channels: int = 1                  # mono
    normalize_loudness: bool = True
    target_dbfs: float = -20.0                # RMS normalization target
    trim_silence: bool = True
    silence_thresh_db: float = -40.0
    min_silence_len_ms: int = 400
    # Long-file chunking (protects memory + enables progress reporting)
    max_chunk_seconds: float = 600.0           # 10 min chunks for very long recordings
    chunk_overlap_seconds: float = 1.0          # avoid clipping words at chunk boundaries
    supported_extensions: tuple = ('.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac', '.opus')

@dataclass(frozen=True)
class ASRConfig:
    """Controls the Faster-Whisper model + decoding behaviour."""

    model_size: str = "small"                  # tiny/base/small/medium/large-v3/distil-large-v3
    device: DeviceLiteral = "auto"
    compute_type: Optional[ComputeType] = None  # None -> auto-resolved from device
    cpu_threads: int = field(default_factory=lambda: max(1, multiprocessing.cpu_count() - 1))
    num_workers: int = 1
    download_root: Optional[str] = None         # None -> ~/.cache/huggingface

    # Decoding / accuracy knobs
    beam_size: int = 5
    best_of: int = 5
    vad_filter: bool = True                     # Silero VAD bundled with faster-whisper
    vad_min_silence_ms: int = 500
    word_timestamps: bool = True
    condition_on_previous_text: bool = True
    temperature: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)  # fallback ladder on low-confidence
    language: Optional[str] = None               # None -> auto-detect
    initial_prompt: Optional[str] = None          # domain vocabulary hint (e.g. product names)


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level Phase 1 pipeline configuration."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    output_dir: Path = Path("output")
    save_intermediate_audio: bool = False        # keep preprocessed wav for debugging
    log_level: str = "INFO"

    def __post_init__(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
