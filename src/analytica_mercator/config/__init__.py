"""Public configuration API exposing the singleton ``config`` and ``REPO_ROOT``."""

from ._config import REPO_ROOT, Config, config
from ._source_registry import (
    SourceEntry,
    SourceRegistryConfig,
    SourceStatus,
    load_sources,
)

__all__ = [
    "REPO_ROOT",
    "config",
    "Config",
    "SourceEntry",
    "SourceRegistryConfig",
    "SourceStatus",
    "load_sources",
]
