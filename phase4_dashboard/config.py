"""
Typed configuration for Phase 4 (Dashboard).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DashboardConfig:
    """Controls what the Streamlit dashboard reads and how it's titled."""

    output_dir: Path = Path("output")
    page_title: str = "Audio Insights Dashboard"
    page_icon: str = "🎙️"
