# Audio Insights NLP

A 4-phase pipeline that turns a raw audio recording (meeting, call, interview) into an
interactive dashboard of transcript, per-aspect sentiment, an executive summary, and
action items — end to end, running locally on Apple Silicon.

```
  audio file
      │
      ▼
┌─────────────┐   transcript.json   ┌──────────────┐   absa.json   ┌────────────────┐   insights.json   ┌──────────────────┐
│  Phase 1    │────────────────────▶│   Phase 2    │──────────────▶│    Phase 3     │──────────────────▶│     Phase 4      │
│  phase1_asr │                     │ phase2_absa  │                │ phase3_summary │                    │ phase4_dashboard │
└─────────────┘                     └──────────────┘                └────────────────┘                    └──────────────────┘
 ASR (transcription)                 Aspect-Based                    Summarization +                        Streamlit
                                      Sentiment Analysis              Insights                                dashboard
```

Each phase reads the previous phase's JSON output and writes its own — there's no
shared database or API layer, just versioned [Pydantic](https://docs.pydantic.dev/)
schemas as the contract between phases. Every phase can be run independently as long
as its input JSON exists in `output/`.

## Phases

### Phase 1 — `phase1_asr/` — Audio Ingestion + ASR

Loads an audio file (`.wav`/`.mp3`/`.m4a`/`.flac`/`.ogg`/`.aac`), resamples/normalizes/
chunks it, and transcribes it with [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
(CTranslate2-backed Whisper inference). Produces a `TranscriptionResult`: timestamped
segments, word-level timings, per-segment confidence, and detected language.

- `audio_processor.py` — pydub-based loading/normalization/silence-trimming/chunking
- `asr_engine.py` — wraps faster-whisper's `WhisperModel`
- `pipeline.py` — `AudioToTranscriptPipeline`, the orchestrator
- `config.py` — `resolve_device()`: ASR always runs on CPU/CUDA (CTranslate2 has no MPS
  backend); downstream transformer models (Phases 2/3) run on MPS on Apple Silicon

Run: `phase1_demo.ipynb`, or `python -m phase1_asr.pipeline --audio <path>`

### Phase 2 — `phase2_absa/` — Aspect-Based Sentiment Analysis

Consumes Phase 1's transcript and finds mentions of configurable aspects (product
quality, customer support, pricing, delivery/logistics by default) via a lexicon-based
extractor, then scores sentiment for each mention with a HuggingFace
`distilbert-base-uncased-finetuned-sst-2-english` classifier. Produces an `ABSAResult`:
per-mention sentiment plus a rolled-up summary per aspect (mention count, net polarity).

- `aspect_extractor.py` — lexicon-based `AspectExtractor` (zero-cost, swappable for a
  trained Aspect Term Extraction model later without touching the rest of the pipeline)
- `sentiment_engine.py` — wraps the HF sentiment classifier
- `pipeline.py` — `ABSAPipeline`, the orchestrator

Run: `phase2_demo.ipynb`, or `python -m phase2_absa.pipeline --transcript <path>`

### Phase 3 — `phase3_summary/` — Summarization + Insights

Consumes Phase 1's transcript and Phase 2's ABSA result. Produces an abstractive
executive summary via a seq2seq model (`sshleifer/distilbart-cnn-12-6`, loaded directly
through `AutoModelForSeq2SeqLM` + `.generate()` rather than the high-level `pipeline()`
API, for stability across transformers versions), plus rule-based aspect highlights,
top positive/negative aspects, and negative-aspect action items — no model needed for
the second half. Produces an `InsightsResult`.

- `summarizer.py` — `SummarizerEngine`, chunks + reduces transcripts over ~650 words
- `insight_builder.py` — `InsightBuilder`, rule-based aggregation over Phase 2's output
- `pipeline.py` — `InsightsPipeline`, the orchestrator

Run: `phase3_demo.ipynb`, or `python -m phase3_summary.pipeline --transcript <path> --absa <path>`

### Phase 4 — `phase4_dashboard/` — Dashboard

A Streamlit app that discovers every recording with output in `output/` and renders it
progressively — a recording is shown as soon as Phase 1 has run for it, with sections
for Phase 2/3 appearing once those phases have run too. Shows overall sentiment,
executive summary, aspect highlight cards with example quotes, action items, and the
full transcript with inline aspect chips per segment.

- `data_loader.py` — rule-based discovery/loading of `output/*_{transcript,absa,insights}.json`
- `app.py` — the Streamlit UI

Run: `streamlit run phase4_dashboard/app.py`

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install transformers streamlit   # kept optional in requirements.txt, see comments there
brew install ffmpeg                  # pydub (Phase 1) shells out to it for MP3/M4A/AAC/OGG decoding
```

Python 3.13, tested on Apple Silicon (MPS acceleration for Phase 2/3's transformer
models; Phase 1's ASR always runs on CPU via CTranslate2, which has no MPS backend).

## Running the pipeline

1. Drop an audio file at `data/sample_audio/<name>.wav` (or point `phase1_demo.ipynb`
   at any file).
2. Run `phase1_demo.ipynb` top to bottom → `output/<name>_transcript.json`
3. Run `phase2_demo.ipynb` top to bottom → `output/<name>_absa.json`
4. Run `phase3_demo.ipynb` top to bottom → `output/<name>_insights.json`
5. `streamlit run phase4_dashboard/app.py` → pick `<name>` from the sidebar

Each notebook's first run downloads its model weights (faster-whisper, then the
sentiment classifier, then the summarizer), cached under `~/.cache/huggingface`
afterwards. Steps 2-5 can be re-run any time without repeating step 1.

## Tests

```bash
pytest tests/ -v
```

Each phase has a `test_phaseN_smoke.py` that exercises its rule-based/deterministic
logic (schema validation, lexicon matching, insight aggregation, file discovery)
without downloading any model — fast enough for CI. The model-backed parts (ASR,
sentiment scoring, summarization) are exercised interactively via the `*_demo.ipynb`
notebooks instead.

## Design notes

- **JSON contracts, not a shared database.** Every phase's schema (`schemas.py`) is a
  versioned Pydantic model with `to_json_file()`/`from_json_file()`. Any phase can be
  rerun, replaced, or run on a different machine as long as it can read the previous
  phase's JSON.
- **Heavy dependencies stay lazy.** Phase 1's `AudioProcessor`/`FasterWhisperASR`
  (needing `pydub`/`faster_whisper`) are lazily imported via `phase1_asr/__init__.py`'s
  `__getattr__`, so Phases 2-4 — which only need Phase 1's Pydantic schema to
  deserialize a transcript, not to produce one — don't need the audio/ASR stack
  installed at all. Phase 2/3's model engines (`SentimentEngine`, `SummarizerEngine`)
  similarly import `transformers`/`torch` lazily inside `__init__`, not at module level.
- **Swappable-by-design.** The lexicon-based `AspectExtractor` (Phase 2) and rule-based
  `InsightBuilder` (Phase 3) are deliberately simple, deterministic first passes —
  documented as swap points for a trained Aspect Term Extraction model or an
  instruction-tuned insight generator later, without changing any other phase.
