"""
phase4_dashboard
=================
Streamlit dashboard for the Real-Time Multimodal Audio-to-Insights
Intelligence Pipeline -- the final phase, consuming everything Phase 1
(`phase1_asr`), Phase 2 (`phase2_absa`), and Phase 3 (`phase3_summary`)
produce.

Renders progressively: a recording with only a Phase 1 transcript is still
shown (later sections say "not run yet" rather than erroring), since a user
may open the dashboard partway through running the pipeline.

Run with (from the repo root):
    streamlit run phase4_dashboard/app.py

Deliberately NOT imported here: `app.py`. It calls `st.set_page_config(...)`
at import time (must be the first Streamlit command executed, and only
valid inside an actual `streamlit run` process), so this module stays
importable -- and testable via `tests/test_phase4_smoke.py` -- without
`streamlit` installed at all, same as Phase 2/3 keep their model-loading
engines out of anything imported for unit tests.

Public API:
    - DashboardConfig                          : typed configuration
    - RecordingBundle                           : loaded transcript+ABSA+insights for one recording
    - discover_recordings, load_recording       : rule-based file discovery/loading (no model, no network)
    - segment_aspect_map, SENTIMENT_COLORS      : rendering helpers
"""

from .config import DashboardConfig
from .data_loader import (
    SENTIMENT_COLORS,
    RecordingBundle,
    discover_recordings,
    load_recording,
    segment_aspect_map,
)

__all__ = [
    "DashboardConfig",
    "RecordingBundle",
    "SENTIMENT_COLORS",
    "discover_recordings",
    "load_recording",
    "segment_aspect_map",
]

__version__ = "0.1.0"
