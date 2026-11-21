"""Pydantic schemas and filtering helpers for the unified instrument universe."""

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator


class InstrumentEntry(BaseModel):
    """Single tradable equity or macroeconomic ETF entry in
    ``configs/instruments.yaml``.
    """

    ticker: str
    full_name: str
    description: str = ""
    groups: list[str] = Field(default_factory=list)

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value: str) -> str:
        """Normalize ticker symbol to uppercase and ensure it is non-empty."""
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("Instrument ticker cannot be empty.")
        return cleaned

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str) -> str:
        """Ensure instrument full_name is non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Instrument full_name cannot be empty.")
        return cleaned

    @field_validator("groups", mode="before")
    @classmethod
    def normalize_groups(cls, value: list[str] | None) -> list[str]:
        """Normalize group labels to lowercase deduplicated strings."""
        if not value:
            return []
        normalized: list[str] = []
        seen: set[str] = set()
        for item in value:
            label = str(item).strip().lower()
            if label and label not in seen:
                seen.add(label)
                normalized.append(label)
        return normalized


class InstrumentsConfig(BaseModel):
    """Unified instrument registry supporting subset queries by group label."""

    default_group: str = "sample"
    registry: list[InstrumentEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_tickers(self) -> "InstrumentsConfig":
        """Reject duplicate ticker symbols in the registry."""
        seen: set[str] = set()
        duplicates: list[str] = []
        for entry in self.registry:
            if entry.ticker in seen:
                duplicates.append(entry.ticker)
            seen.add(entry.ticker)
        if duplicates:
            dup_str = ", ".join(sorted(set(duplicates)))
            raise ValueError(
                f"Duplicate tickers in configs/instruments.yaml: {dup_str}"
            )
        return self

    def get_group(self, group: str | None = None) -> list[InstrumentEntry]:
        """Return instruments matching ``group`` (or ``default_group`` if ``None``).

        Passing ``group="all"`` returns the entire registry without filtering.

        Args:
            group: Target group label (e.g. ``"sample"``, ``"large"``,
                ``"macro_etf"``, ``"all"``).

        Returns:
            Filtered list of :class:`InstrumentEntry` objects.
        """
        target = (group if group is not None else self.default_group).strip().lower()
        if not target or target == "all":
            return list(self.registry)
        return [entry for entry in self.registry if target in entry.groups]

    def get_tickers(self, group: str | None = None) -> list[str]:
        """Return uppercase ticker strings for ``group`` (or ``default_group``).

        Args:
            group: Target group label (e.g. ``"sample"``, ``"large"``,
                ``"macro_etf"``, ``"all"``).

        Returns:
            List of uppercase ticker symbols in registry order.
        """
        return [entry.ticker for entry in self.get_group(group)]

    def to_dataframe(self, group: str | None = None) -> pd.DataFrame:
        """Convert the filtered instrument group into a standard pandas DataFrame.

        Args:
            group: Target group label (defaults to :attr:`default_group`).

        Returns:
            DataFrame with columns ``["ticker", "full_name", "description"]``.
        """
        cols = ["ticker", "full_name", "description"]
        entries = self.get_group(group)
        if not entries:
            return pd.DataFrame(columns=cols)
        records = [
            {
                "ticker": entry.ticker,
                "full_name": entry.full_name,
                "description": entry.description,
            }
            for entry in entries
        ]
        return pd.DataFrame.from_records(records, columns=cols)
