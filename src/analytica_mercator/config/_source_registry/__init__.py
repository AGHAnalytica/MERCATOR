"""Public exports for the source legal and robots registry."""

from .source_registry import (
    DEFAULT_SOURCE_REGISTRY_PATH,
    AccessMethod,
    AlternativeType,
    RobotsPolicy,
    SourceAlternative,
    SourceEntry,
    SourceRegistryConfig,
    SourceStatus,
    TosPolicy,
    load_sources,
)

__all__ = [
    "AccessMethod",
    "AlternativeType",
    "DEFAULT_SOURCE_REGISTRY_PATH",
    "RobotsPolicy",
    "SourceAlternative",
    "SourceEntry",
    "SourceRegistryConfig",
    "SourceStatus",
    "TosPolicy",
    "load_sources",
]
