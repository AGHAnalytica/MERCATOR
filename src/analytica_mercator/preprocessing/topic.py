"""Pydantic schemas for structured LLM topic extraction."""

from pydantic import BaseModel, Field


class ExtractedTopic(BaseModel):
    """Single market-relevant event or phenomenon extracted from an article."""

    name: str = Field(
        ...,
        description=(
            "Short, specific event/phenomenon name (e.g. 'Strait of Hormuz Reopening')."
            "NOT a person, ticker, or news outlet."
        ),
    )
    description: str = Field(
        ...,
        description=(
            "2-3 sentences describing what is happening, based on the article. "
            "May include a brief, general note on market relevance, but must NOT "
            "name specific instruments/tickers or give buy/sell advice."
        ),
    )


class ExtractedTopics(BaseModel):
    """Top-level response container holding all topics extracted from a single
    article.
    """

    topics: list[ExtractedTopic] = Field(
        default_factory=list,
        description="List of market-relevant topics identified in the article.",
    )


class ExtractedTopicImpact(BaseModel):
    """Single instrument impact pair emitted during single-pass extraction."""

    ticker: str = Field(description="Exact ticker symbol from the candidate list.")
    sentiment: float = Field(
        description=(
            "Directional impact on this specific ticker on the fixed 5-point "
            "scale: -1.0, -0.5, 0.0, 0.5, 1.0."
        )
    )


class ExtractedTopicWithImpacts(BaseModel):
    """Market-relevant event together with its directly affected instruments."""

    name: str = Field(
        ...,
        description=(
            "Short, specific event/phenomenon name (e.g. 'OPEC+ Production Cut'). "
            "NOT a person, ticker, or news outlet."
        ),
    )
    description: str = Field(
        ...,
        description=(
            "2-3 sentences describing what is happening based strictly on the "
            "article, without naming tickers or giving buy/sell advice."
        ),
    )
    impacts: list[ExtractedTopicImpact] = Field(
        default_factory=list,
        description=(
            "Directly impacted candidate tickers and their 5-point sentiment "
            "(empty list for broad macro topics or unmapped events)."
        ),
    )


class ExtractedTopicsWithImpacts(BaseModel):
    """Single-pass structured response combining topic extraction and ticker mapping."""

    topics: list[ExtractedTopicWithImpacts] = Field(
        default_factory=list,
        description="Distinct market-relevant events and their instrument impacts.",
    )
