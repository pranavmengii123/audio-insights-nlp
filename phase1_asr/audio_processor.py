"""
AudioProcessor: ingestion + preprocessing layer.

Responsibilities:
    1. Load arbitrary input formats (wav/mp3/m4a/flac/ogg/aac) via pydub
       (which shells out to ffmpeg -- must be installed: `brew install ffmpeg`).
    2. Resample to 16kHz mono PCM (Whisper's native training format).
    3. RMS loudness normalization (quiet recordings hurt ASR accuracy).
    4. Optional leading/trailing silence trim.
    5. Chunk very long recordings into overlapping windows so memory stays
       bounded and progress can be reported incrementally.

Design choice: pydub for format decoding (robust, ffmpeg-backed) + numpy for
the actual sample manipulation, so this module has no hard dependency on
librosa (kept requirements lean; librosa listed as optional in requirements.txt
for anyone who wants spectrogram-based VAD/diagnostics later).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_nonsilent

from .config import AudioConfig
from .logging_config import get_logger

logger = get_logger(__name__)


class AudioProcessingError(RuntimeError):
    """Raised for any unrecoverable audio ingestion failure."""


@dataclass
class AudioChunk:
    """A slice of the (preprocessed) audio, ready for ASR."""

    samples: np.ndarray          # float32, mono, normalized to [-1, 1]
    sample_rate: int
    chunk_index: int
    offset_sec: float            # where this chunk starts in the ORIGINAL audio timeline


class AudioProcessor:
    """Stateless-per-call audio loader/normalizer/chunker."""

    def __init__(self, config: AudioConfig | None = None):
        self.config = config or AudioConfig()
        self._assert_ffmpeg_available()

    @staticmethod
    def _assert_ffmpeg_available() -> None:
        if shutil.which("ffmpeg") is None:
            raise AudioProcessingError(
                "ffmpeg was not found on PATH. On macOS, install it with:\n"
                "    brew install ffmpeg\n"
                "pydub shells out to ffmpeg for MP3/M4A/AAC/OGG decoding."
            )

    def load(self, audio_path: str | Path) -> AudioSegment:
        """Load any supported audio file into a pydub AudioSegment."""
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise AudioProcessingError(f"Audio file not found: {audio_path}")
        if audio_path.suffix.lower() not in self.config.supported_extensions:
            raise AudioProcessingError(
                f"Unsupported extension '{audio_path.suffix}'. "
                f"Supported: {self.config.supported_extensions}"
            )
        logger.info("Loading audio: %s", audio_path)
        try:
            segment = AudioSegment.from_file(audio_path)
        except Exception as exc:  # pydub raises generic CouldntDecodeError etc.
            raise AudioProcessingError(f"Failed to decode '{audio_path}': {exc}") from exc

        logger.info(
            "Loaded: duration=%.2fs, channels=%d, frame_rate=%dHz, sample_width=%dbytes",
            len(segment) / 1000.0,
            segment.channels,
            segment.frame_rate,
            segment.sample_width,
        )
        return segment

    def preprocess(self, segment: AudioSegment) -> AudioSegment:
        """Resample -> mono -> loudness-normalize -> (optional) trim silence."""
        cfg = self.config

        segment = segment.set_frame_rate(cfg.target_sample_rate).set_channels(cfg.target_channels)

        if cfg.normalize_loudness:
            segment = self._normalize_loudness(segment, cfg.target_dbfs)

        if cfg.trim_silence:
            segment = self._trim_silence(segment, cfg.silence_thresh_db, cfg.min_silence_len_ms)

        if len(segment) == 0:
            raise AudioProcessingError(
                "Audio is empty after preprocessing (all silence?). "
                "Check the source file or relax `silence_thresh_db`."
            )
        return segment

    @staticmethod
    def _normalize_loudness(segment: AudioSegment, target_dbfs: float) -> AudioSegment:
        if segment.dBFS == float("-inf"):
            logger.warning("Segment is pure silence; skipping loudness normalization.")
            return segment
        gain = target_dbfs - segment.dBFS
        return segment.apply_gain(gain)

    @staticmethod
    def _trim_silence(segment: AudioSegment, thresh_db: float, min_silence_len_ms: int) -> AudioSegment:
        nonsilent_ranges = detect_nonsilent(
            segment,
            min_silence_len=min_silence_len_ms,
            silence_thresh=segment.dBFS + thresh_db if segment.dBFS != float("-inf") else thresh_db,
        )
        if not nonsilent_ranges:
            logger.warning("No non-silent ranges detected; returning original segment untrimmed.")
            return segment
        start = nonsilent_ranges[0][0]
        end = nonsilent_ranges[-1][1]
        return segment[start:end]

    @staticmethod
    def to_numpy(segment: AudioSegment) -> np.ndarray:
        """Convert a pydub AudioSegment (int PCM) to float32 numpy in [-1, 1], as faster-whisper expects."""
        samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
        max_val = float(1 << (8 * segment.sample_width - 1))
        return samples / max_val

    def chunk(self, segment: AudioSegment) -> List[AudioChunk]:
        """
        Split into overlapping chunks if the recording exceeds `max_chunk_seconds`.
        For typical meeting/interview clips this returns a single chunk.
        """
        cfg = self.config
        total_sec = len(segment) / 1000.0
        if total_sec <= cfg.max_chunk_seconds:
            samples = self.to_numpy(segment)
            return [AudioChunk(samples=samples, sample_rate=cfg.target_sample_rate, chunk_index=0, offset_sec=0.0)]

        logger.info(
            "Audio (%.1fs) exceeds max_chunk_seconds=%.0fs -> splitting into overlapping chunks.",
            total_sec,
            cfg.max_chunk_seconds,
        )
        chunks: List[AudioChunk] = []
        step_ms = int((cfg.max_chunk_seconds - cfg.chunk_overlap_seconds) * 1000)
        window_ms = int(cfg.max_chunk_seconds * 1000)
        idx = 0
        offset_ms = 0
        while offset_ms < len(segment):
            window = segment[offset_ms: offset_ms + window_ms]
            samples = self.to_numpy(window)
            chunks.append(
                AudioChunk(
                    samples=samples,
                    sample_rate=cfg.target_sample_rate,
                    chunk_index=idx,
                    offset_sec=offset_ms / 1000.0,
                )
            )
            idx += 1
            offset_ms += step_ms
        logger.info("Created %d chunk(s).", len(chunks))
        return chunks

    def run(self, audio_path: str | Path) -> tuple[List[AudioChunk], float]:
        """Full ingestion pipeline: load -> preprocess -> chunk. Returns (chunks, original_duration_sec)."""
        raw = self.load(audio_path)
        original_duration_sec = len(raw) / 1000.0
        processed = self.preprocess(raw)
        chunks = self.chunk(processed)
        return chunks, original_duration_sec
