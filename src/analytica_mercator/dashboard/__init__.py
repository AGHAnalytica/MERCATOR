"""Offline-first visualization dashboard package for AGH Analytica MERCATOR.

Provides typed Parquet data loaders, HDBSCAN 2D semantic projection helpers,
and a self-contained FastAPI application showcasing the dual-path NLP pipeline,
macro cluster map, and multi-variant backtest arena.
"""

from analytica_mercator.dashboard.app import create_app
from analytica_mercator.dashboard.data_service import (
    DashboardDataService,
    DashboardPaths,
)

__all__ = [
    "DashboardDataService",
    "DashboardPaths",
    "create_app",
]
