"""
FasterWhisperASR: thin, production-hardened wrapper around faster-whisper's
WhisperModel.

Why wrap it instead of calling WhisperModel directly in notebooks:
    - Centralizes the CPU-vs-MPS device-resolution logic (see config.py docstring).
    - Converts faster-whisper's generator-based segment output into our
      validated Pydantic schema (schemas.py) -- the Phase 2/3 contract.
    - Adds timing/instrumentation (real-time factor) needed for the
      Streamlit dashboard's "processing stats" panel later.
    - Handles multi-chunk stitching for long recordings (offsets timestamps
      back into the original audio's timeline).
"""

from __future__ import annotations

import time
from typing import List

from faster_whisper import WhisperModel

from .audio_processor import AudioChunk
from .config import ASRConfig, resolve_device
from .logging_config import get_logger
from .schemas import ModelInfo, TranscriptSegment, WordTiming

logger = get_logger(__name__)


class FasterWhisperASR:
    """Loads a Faster-Whisper model once and transcribes AudioChunks."""

    def __init__(self, config: ASRConfig | None = None):
        self.config = config or ASRConfig()
        resolved = resolve_device(self.config.device)
        self._device = resolved["asr_device"]
        self._compute_type = self.config.compute_type or resolved["asr_compute_type"]

        if self.config.device == "mps":
            logger.warning(
                "device='mps' was requested for ASR, but CTranslate2 (faster-whisper's "
                "backend) has no MPS support. Falling back to device='%s', "
                "compute_type='%s'. See config.py module docstring for details.",
                self._device, self._compute_type,
            )

        logger.info(
            "Loading Faster-Whisper model '%s' (device=%s, compute_type=%s, cpu_threads=%d)...",
            self.config.model_size, self._device, self._compute_type, self.config.cpu_threads,
        )
        t0 = time.perf_counter()
        self._model = WhisperModel(
            self.config.model_size,
            device=self._device,
            compute_type=self._compute_type,
            cpu_threads=self.config.cpu_threads,
            num_workers=self.config.num_workers,
            download_root=self.config.download_root,
        )
        logger.info("Model loaded in %.2fs.", time.perf_counter() - t0)

    @property
    def device_info(self) -> dict:
        return {"device": self._device, "compute_type": self._compute_type}

    def transcribe_chunk(self, chunk: AudioChunk) -> tuple[List[TranscriptSegment], str, float]:
        """
        Transcribe a single AudioChunk. Returns (segments, detected_language, language_probability).
        Segment timestamps are offset by `chunk.offset_sec` so they land in the
        ORIGINAL audio's global timeline -- callers should NOT re-offset.
        """
        cfg = self.config
        segments_iter, info = self._model.transcribe(
            chunk.samples,
            language=cfg.language,
            beam_size=cfg.beam_size,
            best_of=cfg.best_of,
            temperature=cfg.temperature,
            vad_filter=cfg.vad_filter,
            vad_parameters={"min_silence_duration_ms": cfg.vad_min_silence_ms},
            word_timestamps=cfg.word_timestamps,
            condition_on_previous_text=cfg.condition_on_previous_text,
            initial_prompt=cfg.initial_prompt,
        )

        out: List[TranscriptSegment] = []
        for i, seg in enumerate(segments_iter):
            words = []
            if seg.words:
                words = [
                    WordTiming(
                        word=w.word.strip(),
                        start=round(w.start + chunk.offset_sec, 3),
                        end=round(w.end + chunk.offset_sec, 3),
                        probability=round(float(w.probability), 4),
                    )
                    for w in seg.words
                ]
            out.append(
                TranscriptSegment(
                    id=i,  # re-numbered globally by the caller (ASREngine.transcribe)
                    start=round(seg.start + chunk.offset_sec, 3),
                    end=round(seg.end + chunk.offset_sec, 3),
                    text=seg.text.strip(),
                    avg_logprob=round(float(seg.avg_logprob), 4),
                    no_speech_prob=round(float(seg.no_speech_prob), 4),
                    compression_ratio=round(float(seg.compression_ratio), 4),
                    words=words,
                )
            )
        return out, info.language, float(info.language_probability)

    def transcribe(self, chunks: List[AudioChunk]) -> tuple[List[TranscriptSegment], str, float, float]:
        """
        Transcribe all chunks of a (possibly long) recording and stitch results.
        Returns (all_segments, detected_language, language_probability, processing_time_sec).
        """
        t0 = time.perf_counter()
        all_segments: List[TranscriptSegment] = []
        detected_language = "unknown"
        language_probability = 0.0

        for chunk in chunks:
            logger.info("Transcribing chunk %d (offset=%.1fs, %d samples)...",
                        chunk.chunk_index, chunk.offset_sec, len(chunk.samples))
            segs, lang, lang_prob = self.transcribe_chunk(chunk)
            if chunk.chunk_index == 0:
                detected_language, language_probability = lang, lang_prob
            all_segments.extend(segs)

        # Re-number globally + drop any duplicate/overlapping segments introduced
        # by chunk_overlap_seconds (keep the first occurrence by start time).
        all_segments.sort(key=lambda s: s.start)
        deduped: List[TranscriptSegment] = []
        for seg in all_segments:
            if deduped and seg.start < deduped[-1].end - 0.05 and seg.text == deduped[-1].text:
                continue  # skip near-duplicate from overlap window
            deduped.append(seg)
        for new_id, seg in enumerate(deduped):
            seg.id = new_id  # TranscriptSegment is a mutable pydantic model

        elapsed = time.perf_counter() - t0
        logger.info("Transcription complete: %d segments, %.2fs elapsed.", len(deduped), elapsed)
        return deduped, detected_language, language_probability, elapsed

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            model_size=self.config.model_size,
            compute_type=self._compute_type,
            device=self._device,
        )
