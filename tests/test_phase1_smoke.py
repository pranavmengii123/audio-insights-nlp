"""
Smoke tests for Phase 1 -- these validate WIRING (files load, arrays flow through,
schemas validate), not transcription ACCURACY. They intentionally use a synthetic
sine-wave WAV so they run in CI / any machine without needing a real speech sample
or a network download of a Whisper model for the audio-processing checks.

Run with:  pytest tests/test_phase1_smoke.py -v
"""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from phase1_asr.audio_processor import AudioProcessor, AudioProcessingError
from phase1_asr.config import AudioConfig, resolve_device


@pytest.fixture
def synthetic_wav(tmp_path: Path) -> Path:
    """Generates a 3-second, 440Hz sine tone WAV (44.1kHz, mono, 16-bit)."""
    sample_rate = 44_100
    duration_sec = 3
    freq_hz = 440.0
    n_samples = sample_rate * duration_sec

    t = np.linspace(0, duration_sec, n_samples, endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * freq_hz * t) * 32767).astype(np.int16)

    wav_path = tmp_path / "synthetic_tone.wav"
    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(tone.tobytes())
    return wav_path


def test_resolve_device_never_requests_mps_for_asr():
    """CTranslate2 has no MPS backend -- resolve_device must always keep asr_device in {cpu, cuda}."""
    for requested in ("auto", "cpu", "cuda", "mps"):
        resolved = resolve_device(requested)
        assert resolved["asr_device"] in ("cpu", "cuda")
        assert resolved["asr_compute_type"] in ("int8", "float16")


def test_audio_processor_rejects_missing_file():
    processor = AudioProcessor(AudioConfig())
    with pytest.raises(AudioProcessingError):
        processor.load("this/path/does/not_exist.wav")


def test_audio_processor_rejects_unsupported_extension(tmp_path: Path):
    processor = AudioProcessor(AudioConfig())
    fake_file = tmp_path / "notes.txt"
    fake_file.write_text("not audio")
    with pytest.raises(AudioProcessingError):
        processor.load(fake_file)


def test_audio_processor_full_run_produces_valid_chunks(synthetic_wav: Path):
    processor = AudioProcessor(AudioConfig(trim_silence=False))  # tone has no silence to trim
    chunks, original_duration_sec = processor.run(synthetic_wav)

    assert original_duration_sec == pytest.approx(3.0, abs=0.05)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.sample_rate == 16_000  # resampled from 44.1kHz -> target_sample_rate
    assert chunk.samples.dtype == np.float32
    assert np.max(np.abs(chunk.samples)) <= 1.0 + 1e-3  # normalized to [-1, 1]
    assert len(chunk.samples) > 0


def test_long_audio_is_chunked(synthetic_wav: Path):
    # Force a tiny max_chunk_seconds so our 3s tone gets split into multiple chunks.
    cfg = AudioConfig(trim_silence=False, max_chunk_seconds=1.0, chunk_overlap_seconds=0.1)
    processor = AudioProcessor(cfg)
    chunks, _ = processor.run(synthetic_wav)
    assert len(chunks) >= 2
    assert chunks[0].offset_sec == 0.0
    assert chunks[1].offset_sec > 0.0
