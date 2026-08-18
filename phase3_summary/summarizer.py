"""
SummarizerEngine: thin wrapper around a HuggingFace `transformers` seq2seq
summarization model, mirroring the wrapping pattern
`phase2_absa/sentiment_engine.py` uses for the sentiment model.

Why load the model directly (`AutoModelForSeq2SeqLM` + `.generate()`)
instead of `transformers.pipeline("summarization", ...)`:
    - Some `transformers` releases have reorganized (or dropped) high-level
      task names like "summarization"/"translation" out of the pipeline
      task registry (`PIPELINE_REGISTRY.check_task` raises
      `KeyError: "Unknown task summarization"` in that case), while
      `AutoModelForSeq2SeqLM.generate()` is the stable, low-level API for
      running any seq2seq checkpoint (BART/T5/Pegasus/etc.) and isn't tied
      to which task strings a given transformers version happens to expose.
    - It also gives direct control over generation parameters
      (num_beams, do_sample, ...) rather than going through the pipeline
      wrapper's defaults.

Why wrap it at all instead of calling this directly in notebooks:
    - Centralizes device resolution (reuses `phase1_asr.config.resolve_device`
      so this runs on MPS on Apple Silicon, same as Phase 2's sentiment model).
    - Loads the model once and reuses it across calls.
    - Chunks transcripts that exceed BART's ~1024-token input cap and
      reduces per-chunk summaries into one, so callers never have to think
      about it.

Requires `transformers` + `torch` -- already required by Phase 2, so this
adds no new pip dependency.
"""

from __future__ import annotations

import time
from typing import List

from .config import SummaryConfig

try:
    from phase1_asr.logging_config import get_logger
except ImportError:  # pragma: no cover - phase1_asr should always be importable in this repo
    import logging

    def get_logger(name: str) -> "logging.Logger":  # type: ignore[no-redef]
        return logging.getLogger(name)

logger = get_logger(__name__)


class SummarizerEngine:
    """Loads a transformers seq2seq summarization model once and summarizes text."""

    def __init__(self, config: SummaryConfig | None = None):
        self.config = config or SummaryConfig()

        from phase1_asr.config import resolve_device

        resolved = resolve_device(self.config.device)
        self._device = resolved["torch_device"]  # "mps" | "cuda" | "cpu"

        logger.info(
            "Loading summarization model '%s' (device=%s)...",
            self.config.model_name, self._device,
        )
        t0 = time.perf_counter()

        # Imported lazily so `phase3_summary.insight_builder` / `.schemas`
        # stay importable (e.g. for unit tests) without `transformers`/`torch`
        # installed at all -- same pattern as Phase 2's SentimentEngine.
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_name)
        self._model.to(self._device)
        self._model.eval()

        logger.info("Summarization model loaded in %.2fs.", time.perf_counter() - t0)

    @property
    def device_info(self) -> dict:
        return {"device": self._device, "model": self.config.model_name}

    def summarize(self, text: str) -> str:
        """Summarize arbitrary-length text, chunking + reducing if needed."""
        text = text.strip()
        if not text:
            return ""

        word_count = len(text.split())
        # Very short transcripts: the model tends to either error (input
        # shorter than min_length) or just parrot the input back -- skip
        # the model call entirely and return the text as-is.
        if word_count <= self.config.min_summary_tokens:
            return text

        chunks = self._chunk_by_words(text, self.config.approx_words_per_chunk)
        chunk_summaries = [self._summarize_chunk(c) for c in chunks]
        if len(chunk_summaries) == 1:
            return chunk_summaries[0]

        # Reduce step: one more summarization pass over the concatenated
        # chunk summaries (a minimal map-reduce, no extra dependency needed).
        logger.info("Reducing %d chunk summaries into one.", len(chunk_summaries))
        return self._summarize_chunk(" ".join(chunk_summaries))

    def _summarize_chunk(self, text: str) -> str:
        # min_length must not exceed the input's own token count, or
        # generation raises / degrades -- clamp defensively against word
        # count as a cheap proxy.
        safe_min = min(self.config.min_summary_tokens, max(1, len(text.split()) - 1))

        inputs = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=1024,
        ).to(self._device)

        with self._torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_length=self.config.max_summary_tokens,
                min_length=safe_min,
                do_sample=self.config.do_sample,
                num_beams=1 if self.config.do_sample else self.config.num_beams,
            )

        return self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    @staticmethod
    def _chunk_by_words(text: str, words_per_chunk: int) -> List[str]:
        words = text.split()
        chunks = [
            " ".join(words[i:i + words_per_chunk])
            for i in range(0, len(words), words_per_chunk)
        ]
        return chunks or [text]
