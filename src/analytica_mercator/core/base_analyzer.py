"""Base infrastructure for LLM-backed pipeline analyzers.

Provides thread-pooled OpenAI structured-output calls with exponential backoff,
instrument universe loading, and Hive-partitioned Parquet persistence via PyArrow.
"""

import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar, cast

import pandas as pd
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)

from analytica_mercator.config import config

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")

_REASONING_MODEL_RE = re.compile(r"^(?:gpt-5|o[134])", re.IGNORECASE)


def supports_reasoning_effort(model_name: str) -> bool:
    """Return True if ``model_name`` accepts OpenAI's ``reasoning_effort`` parameter."""
    return bool(_REASONING_MODEL_RE.match(model_name.strip()))


def build_openai_client(base_url: str | None = None) -> OpenAI:
    """Construct an :class:`openai.OpenAI` client for OpenAI or an OpenAI-compatible
    server (such as Ollama via ``OPENAI_BASE_URL`` or ``models.base_url``).

    Args:
        base_url: Optional API base URL override (e.g.
            ``"http://192.168.1.50:11434/v1"``).

    Returns:
        Configured :class:`openai.OpenAI` client instance.

    Raises:
        ValueError: If targeting standard OpenAI without ``OPENAI_API_KEY`` set.
    """
    resolved_base_url = (
        base_url
        or config.hyperparams.models.base_url
        or os.getenv("OPENAI_BASE_URL")
        or None
    )
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        if resolved_base_url:
            api_key = "ollama"
        else:
            raise ValueError(
                "Critical Security Error: OPENAI_API_KEY is not set in the environment."
            )
    if resolved_base_url:
        return OpenAI(api_key=api_key, base_url=resolved_base_url)
    return OpenAI(api_key=api_key)


def _is_transient_rate_limit(exception: BaseException) -> bool:
    """Return True for transient TPM/RPM rate limits and False for permanent quota
    exhaustion.
    """
    if not isinstance(exception, RateLimitError):
        return False

    code = getattr(exception, "code", None)
    err_type = getattr(exception, "type", None)
    body = getattr(exception, "body", None)

    is_exhausted = (
        code in ("credit_balance_exhausted", "insufficient_quota")
        or err_type == "insufficient_quota"
        or (
            isinstance(body, dict)
            and isinstance(body.get("error"), dict)
            and (
                body["error"].get("code") == "credit_balance_exhausted"
                or body["error"].get("type") == "insufficient_quota"
            )
        )
    )
    if is_exhausted:
        logger.critical(
            "OpenAI billing error: insufficient quota / credit_balance_exhausted. "
            "Add credits at https://platform.openai.com/settings/organization/billing/."
        )
        return False
    return True


def _is_transient_openai_error(exception: BaseException) -> bool:
    """Return True for retryable OpenAI rate-limit, timeout, connection, or 5xx
    errors.
    """
    if isinstance(exception, RateLimitError):
        return _is_transient_rate_limit(exception)
    return isinstance(
        exception, (APITimeoutError, APIConnectionError, InternalServerError)
    )


def load_instrument_universe(
    instruments_path: str | Path | None = None,
    group: str | None = None,
) -> tuple[pd.DataFrame, set[str], dict[str, str]]:
    """Load the tradable instrument table and build lookup structures for validation and
    prompts.

    Loads directly from ``config.instruments`` filtered by ``group`` when
    ``instruments_path`` is ``None`` or does not exist on disk.

    Args:
        instruments_path: Optional path to a CSV file with ``ticker`` and
            ``full_name`` columns.
        group: Optional group label from ``configs/instruments.yaml`` (e.g.
            ``"sample"``, ``"large"``, ``"macro_etf"``, ``"all"``).

    Returns:
        Tuple of ``(instruments_df, valid_tickers_set, ticker_to_full_name_dict)``.
    """
    if instruments_path is not None:
        resolved_path = Path(instruments_path)
        if resolved_path.exists():
            df = pd.read_csv(resolved_path)
        else:
            logger.warning(
                f"Instruments CSV not found at {resolved_path}; "
                "falling back to config.instruments."
            )
            df = config.instruments.to_dataframe(group=group)
    else:
        df = config.instruments.to_dataframe(group=group)

    tickers = df["ticker"].dropna().astype(str).str.strip()
    names = df["full_name"].fillna("").astype(str).str.strip()
    valid_tickers = set(tickers)
    available_instruments = dict(zip(tickers, names, strict=False))
    return df, valid_tickers, available_instruments


class BaseAnalyzer:
    """Base class providing OpenAI structured-output retries, paced thread parallelism,
    and
    Parquet export.
    """

    def __init__(
        self,
        max_workers: int | None = None,
        request_delay: float | None = None,
        base_url: str | None = None,
    ):
        """Initialize the OpenAI client and concurrency settings from config or
        overrides.

        Args:
            max_workers: Maximum concurrent LLM threads (defaults to
                ``config.hyperparams.models.max_workers``).
            request_delay: Pacing delay in seconds between thread submissions.
            base_url: Optional OpenAI-compatible base URL (e.g. local Ollama).

        Raises:
            ValueError: If targeting OpenAI and ``OPENAI_API_KEY`` is unset.
        """
        self.client = build_openai_client(base_url=base_url)
        self.max_workers = (
            max_workers
            if max_workers is not None
            else int(config.hyperparams.models.max_workers)
        )
        self.request_delay = (
            request_delay
            if request_delay is not None
            else float(config.hyperparams.models.request_delay)
        )

    def _build_retrying(self) -> Retrying:
        """Build a configured Tenacity retry loop for transient OpenAI API errors."""
        models_cfg = config.hyperparams.models
        return Retrying(
            stop=stop_after_attempt(int(models_cfg.retry_attempts)),
            wait=wait_exponential(
                multiplier=1.5,
                min=float(models_cfg.retry_min_wait),
                max=float(models_cfg.retry_max_wait),
            )
            + wait_random(0.5, 3.0),
            retry=retry_if_exception(_is_transient_openai_error),
            before_sleep=lambda retry_state: logger.warning(
                f"Transient OpenAI error. Sleeping for "
                f"{retry_state.upcoming_sleep:.1f}s "
                f"(Attempt {retry_state.attempt_number})..."
            ),
            reraise=True,
        )

    def _call_openai_api_with_retry(
        self,
        prompt: str,
        schema: type[BaseModel],
        *,
        system_prompt: str | None = None,
    ) -> BaseModel:
        """Call OpenAI structured outputs with exponential backoff on transient errors.

        Args:
            prompt: User prompt sent to the configured LLM.
            schema: Pydantic model class enforcing the response JSON schema.
            system_prompt: Optional static system prompt enabling prefix caching.

        Returns:
            Parsed and validated instance of ``schema``.

        Raises:
            ValueError: If the API returns an empty or refused structured payload.
        """
        models_cfg = config.hyperparams.models
        model_name = str(models_cfg.llm)
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        parse_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "response_format": schema,
        }
        effort = models_cfg.reasoning_effort
        if effort and supports_reasoning_effort(model_name):
            parse_kwargs["reasoning_effort"] = effort

        for attempt in self._build_retrying():
            with attempt:
                response = self.client.beta.chat.completions.parse(**parse_kwargs)
                message = response.choices[0].message
                parsed = message.parsed
                if parsed is None:
                    refusal = getattr(message, "refusal", None)
                    raise ValueError(
                        "OpenAI structured output returned no parsed payload"
                        + (f" (refusal: {refusal})" if refusal else ".")
                    )
                return cast(BaseModel, parsed)
        raise RuntimeError("Exhausted OpenAI retry loop.")

    def _parallel_map(self, fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
        """Execute ``fn`` across ``items`` using a paced thread pool while preserving
        input order.

        Args:
            fn: Callable applied to each element.
            items: Sequence of inputs.

        Returns:
            List of results in the exact order of ``items``.
        """
        if not items:
            return []

        workers = min(self.max_workers, len(items))
        if workers <= 1:
            return [fn(item) for item in items]

        def paced_fn(index_and_item: tuple[int, T]) -> tuple[int, R]:
            idx, item = index_and_item
            if self.request_delay > 0:
                delay = (
                    idx * self.request_delay if idx < workers else self.request_delay
                )
                time.sleep(delay)
            return idx, fn(item)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = ex.map(paced_fn, enumerate(items))
            return [r for _, r in results]

    @staticmethod
    def save_trends(result_df: pd.DataFrame, output_path: str | Path) -> bool:
        """Append ``result_df`` to a date-partitioned Parquet dataset using PyArrow.

        Partitions by ``date_partition`` derived from ``current_time`` (or ``date``).
        Writes unique batch files inside each Hive partition directory without
        overwriting history.

        Args:
            result_df: DataFrame of trends to persist.
            output_path: Root directory for the partitioned Parquet dataset.

        Returns:
            True if written successfully, False if ``result_df`` is empty or an error
            occurred.
        """
        if result_df.empty:
            logger.info("DataFrame is empty. Skipping Parquet save operation.")
            return False

        try:
            out_dir = Path(output_path)
            time_col = "current_time" if "current_time" in result_df.columns else "date"
            df_to_save = result_df.copy()
            df_to_save["date_partition"] = pd.to_datetime(
                df_to_save[time_col]
            ).dt.date.astype(str)

            for date_part, group in df_to_save.groupby("date_partition", sort=False):
                part_dir = out_dir / f"date_partition={date_part}"
                part_dir.mkdir(parents=True, exist_ok=True)
                file_path = part_dir / f"part_{uuid.uuid4().hex[:12]}.parquet"
                group.drop(columns=["date_partition"]).to_parquet(
                    file_path, engine="pyarrow", index=False
                )

            logger.info(f"Saved partitioned Parquet dataset to {out_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to save results to Parquet: {e}")
            return False
