"""Pluggable OpenAI execution backends supporting real-time and Batch API modes.

Provides a unified :class:`LLMBackend` interface so pipeline stages and historical
backtests can switch between standard synchronous OpenAI calls
(:class:`RealtimeLLMBackend`) and 50%-cheaper asynchronous OpenAI Batch API jobs
(:class:`OpenAIBatchLLMBackend`) via a single configuration or CLI toggle.
"""

import hashlib
import json
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from openai import OpenAI
from openai.lib._parsing import type_to_response_format_param
from pydantic import BaseModel

from analytica_mercator.config import config
from analytica_mercator.core.base_analyzer import (
    BaseAnalyzer,
    build_openai_client,
    supports_reasoning_effort,
)

logger = logging.getLogger(__name__)

LLMMode = Literal["realtime", "batch"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)

_TERMINAL_BATCH_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})


class LLMBackend(ABC):
    """Abstract execution backend for structured LLM calls and batch embeddings.

    Separates prompt/schema construction from transport so callers can switch
    between real-time OpenAI API calls and OpenAI Batch API JSONL jobs without
    duplicating business logic.
    """

    @abstractmethod
    def parse_structured_batch(
        self,
        items: Sequence[tuple[str, str]],
        schema: type[SchemaT],
        *,
        stage: str,
        system_prompt: str | None = None,
    ) -> dict[str, SchemaT]:
        """Execute structured-output chat completions for ``(custom_id, prompt)`` pairs.

        Args:
            items: Sequence of ``(custom_id, prompt)`` tuples with unique IDs.
            schema: Pydantic :class:`BaseModel` subclass enforcing JSON output.
            stage: Logical pipeline stage name (used for logging and batch manifests).
            system_prompt: Optional static system prompt shared across all items to
                enable prefix caching on OpenAI and local llama.cpp/Ollama backends.

        Returns:
            Mapping of ``custom_id`` to validated ``schema`` instance for every
            item that succeeded.
        """

    @abstractmethod
    def embed_batch(
        self,
        items: Sequence[tuple[str, str]],
        *,
        stage: str,
    ) -> dict[str, list[float]]:
        """Generate embedding vectors for ``(custom_id, text)`` pairs.

        Args:
            items: Sequence of ``(custom_id, text)`` tuples with unique IDs.
            stage: Logical pipeline stage name (used for logging and batch manifests).

        Returns:
            Mapping of ``custom_id`` to float embedding vector.
        """


class RealtimeLLMBackend(LLMBackend):
    """Standard real-time OpenAI backend using paced threads and Tenacity retries."""

    def __init__(self, analyzer: BaseAnalyzer | None = None) -> None:
        """Initialize the real-time backend with an optional :class:`BaseAnalyzer`.

        Args:
            analyzer: Pre-configured analyzer providing OpenAI client, thread
                pacing, and Tenacity retry configuration.
        """
        self._analyzer = analyzer or BaseAnalyzer()

    @classmethod
    def build_default(cls) -> "RealtimeLLMBackend":
        """Construct a production :class:`RealtimeLLMBackend` from configuration."""
        return cls(analyzer=BaseAnalyzer())

    def parse_structured_batch(
        self,
        items: Sequence[tuple[str, str]],
        schema: type[SchemaT],
        *,
        stage: str,
        system_prompt: str | None = None,
    ) -> dict[str, SchemaT]:
        """Run structured-output completions concurrently via real-time OpenAI API."""
        if not items:
            return {}

        def _call_one(entry: tuple[str, str]) -> tuple[str, SchemaT | None]:
            custom_id, prompt = entry
            try:
                if system_prompt:
                    parsed = self._analyzer._call_openai_api_with_retry(
                        prompt, schema, system_prompt=system_prompt
                    )
                else:
                    parsed = self._analyzer._call_openai_api_with_retry(prompt, schema)
                return custom_id, cast(SchemaT, parsed)
            except Exception as exc:
                logger.error(
                    f"[{stage}] Real-time LLM call failed for {custom_id}: {exc}"
                )
                return custom_id, None

        results = self._analyzer._parallel_map(_call_one, items)
        return {
            custom_id: parsed for custom_id, parsed in results if parsed is not None
        }

    def embed_batch(
        self,
        items: Sequence[tuple[str, str]],
        *,
        stage: str,
    ) -> dict[str, list[float]]:
        """Generate embeddings via real-time chunked ``embeddings.create`` calls."""
        if not items:
            return {}

        chunk_size = int(config.hyperparams.models.embedding_batch_size)
        model_name = str(config.hyperparams.models.embedding)
        output: dict[str, list[float]] = {}

        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            texts = [text for _, text in chunk]
            for attempt in self._analyzer._build_retrying():
                with attempt:
                    response = self._analyzer.client.embeddings.create(
                        input=texts, model=model_name
                    )
                    for (custom_id, _), emb_item in zip(
                        chunk, response.data, strict=True
                    ):
                        output[custom_id] = list(emb_item.embedding)
        logger.info(f"[{stage}] Real-time embedded {len(output)}/{len(items)} item(s).")
        return output


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON ``payload`` to ``path`` via a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _build_chat_jsonl_line(
    custom_id: str,
    prompt: str,
    *,
    model: str,
    response_format: dict[str, Any],
    reasoning_effort: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """Serialize one ``/v1/chat/completions`` Structured Outputs Batch API line."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "response_format": response_format,
    }
    if reasoning_effort and supports_reasoning_effort(model):
        body["reasoning_effort"] = reasoning_effort
    record = {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": body,
    }
    return json.dumps(record, ensure_ascii=False)


def _compute_stage_fingerprint(
    endpoint: str,
    lines: Sequence[str],
) -> str:
    """Compute a deterministic SHA-256 fingerprint over a stage's JSONL requests."""
    hasher = hashlib.sha256()
    hasher.update(endpoint.encode("utf-8"))
    hasher.update(b"\n")
    for line in lines:
        hasher.update(line.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _build_embedding_jsonl_line(
    custom_id: str,
    texts: list[str],
    *,
    model: str,
) -> str:
    """Serialize one chunked ``/v1/embeddings`` OpenAI Batch API JSONL line."""
    record = {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/embeddings",
        "body": {
            "model": model,
            "input": texts,
        },
    }
    return json.dumps(record, ensure_ascii=False)


def _write_jsonl_shards(
    lines: Sequence[str],
    stage_dir: Path,
    stage: str,
    *,
    max_requests: int,
    max_bytes: int,
) -> list[Path]:
    """Shard JSONL ``lines`` within OpenAI Batch API request-count and byte limits.

    Args:
        lines: Individual JSONL strings (without trailing newlines).
        stage_dir: Output directory for shard ``.jsonl`` files.
        stage: Stage prefix used in shard filenames.
        max_requests: Maximum lines per shard (<= 50,000 for OpenAI Batch API).
        max_bytes: Maximum UTF-8 byte size per shard (<= 200 MB for OpenAI Batch API).

    Returns:
        Ordered list of written shard file paths.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: list[Path] = []
    current_lines: list[str] = []
    current_bytes = 0

    def _flush_shard() -> None:
        if not current_lines:
            return
        idx = len(shard_paths)
        shard_path = stage_dir / f"{stage}_input_shard_{idx:03d}.jsonl"
        shard_path.write_text("\n".join(current_lines) + "\n", encoding="utf-8")
        shard_paths.append(shard_path)

    for line in lines:
        encoded_size = len(line.encode("utf-8")) + 1
        if current_lines and (
            len(current_lines) >= max_requests
            or current_bytes + encoded_size > max_bytes
        ):
            _flush_shard()
            current_lines = []
            current_bytes = 0
        current_lines.append(line)
        current_bytes += encoded_size

    _flush_shard()
    return shard_paths


class OpenAIBatchLLMBackend(LLMBackend):
    """Asynchronous OpenAI Batch API backend (-50% cost) with resumable manifests.

    Submits sharded JSONL files to OpenAI's Batch API (``/v1/chat/completions`` and
    ``/v1/embeddings``), persists per-stage job manifests to ``batch_dir`` so
    interrupted runs resume polling existing ``batch_id`` values without
    double-billing, and parses results back into typed Pydantic models or float
    embeddings.
    """

    def __init__(
        self,
        *,
        client: OpenAI | None = None,
        batch_dir: Path | None = None,
        llm_model: str | None = None,
        embedding_model: str | None = None,
        embedding_batch_size: int | None = None,
        reasoning_effort: str | None = None,
        completion_window: str | None = None,
        poll_interval_seconds: float | None = None,
        max_requests_per_batch: int | None = None,
        max_batch_bytes: int | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the OpenAI Batch API backend.

        Args:
            client: Optional injected :class:`openai.OpenAI` client.
            batch_dir: Working directory for JSONL shards, manifests, and outputs.
            llm_model: Chat completion model name override.
            embedding_model: Embedding model name override.
            embedding_batch_size: Number of texts packed per embedding JSONL line.
            completion_window: OpenAI Batch API completion window (``"24h"``).
            poll_interval_seconds: Delay between batch status polls.
            max_requests_per_batch: Max JSONL lines per uploaded batch file.
            max_batch_bytes: Max UTF-8 bytes per uploaded batch file.
            sleep_fn: Sleep callable injected for deterministic offline tests.

        Raises:
            ValueError: If ``client`` is omitted and ``OPENAI_API_KEY`` is unset.
        """
        if client is None:
            client = build_openai_client()

        models_cfg = config.hyperparams.models
        batch_cfg = config.backtesting.openai_batch

        self.client = client
        self.batch_dir = Path(batch_dir or config.paths.historical.batch_dir)
        self.llm_model = str(llm_model or models_cfg.llm)
        self.embedding_model = str(embedding_model or models_cfg.embedding)
        self.embedding_batch_size = int(
            embedding_batch_size or models_cfg.embedding_batch_size
        )
        self.reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else models_cfg.reasoning_effort
        )
        self.completion_window = str(completion_window or batch_cfg.completion_window)
        self.poll_interval_seconds = float(
            poll_interval_seconds
            if poll_interval_seconds is not None
            else batch_cfg.poll_interval_seconds
        )
        self.max_requests_per_batch = int(
            max_requests_per_batch or batch_cfg.max_requests_per_batch
        )
        self.max_batch_bytes = int(max_batch_bytes or batch_cfg.max_batch_bytes)
        self._sleep = sleep_fn

    @classmethod
    def build_default(cls, batch_dir: Path | None = None) -> "OpenAIBatchLLMBackend":
        """Construct a production :class:`OpenAIBatchLLMBackend` from configuration."""
        return cls(batch_dir=batch_dir)

    def _run_batch_stage(
        self,
        *,
        stage: str,
        endpoint: Literal["/v1/chat/completions", "/v1/embeddings"],
        lines: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Submit (or resume), poll, and download all JSONL shards for one stage."""
        if not lines:
            return []

        fingerprint = _compute_stage_fingerprint(endpoint, lines)
        stage_dir = self.batch_dir / stage / fingerprint[:12]
        stage_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = stage_dir / f"{stage}_manifest.json"

        manifest: dict[str, Any]
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            logger.info(
                f"[{stage}] Resuming existing OpenAI Batch manifest at {manifest_path} "
                f"({len(manifest.get('shards', []))} shard(s))."
            )
        else:
            shard_paths = _write_jsonl_shards(
                lines,
                stage_dir,
                stage,
                max_requests=self.max_requests_per_batch,
                max_bytes=self.max_batch_bytes,
            )
            manifest = {
                "stage": stage,
                "endpoint": endpoint,
                "input_fingerprint": fingerprint,
                "total_requests": len(lines),
                "shards": [
                    {
                        "shard_index": idx,
                        "input_path": str(path),
                        "input_file_id": None,
                        "batch_id": None,
                        "status": "pending_upload",
                        "output_file_id": None,
                        "error_file_id": None,
                        "output_path": None,
                    }
                    for idx, path in enumerate(shard_paths)
                ],
            }
            _atomic_write_json(manifest_path, manifest)

        # Phase 1: Upload and create any unsubmitted shards
        for shard in manifest["shards"]:
            if shard["batch_id"] is not None:
                continue
            input_path = Path(shard["input_path"])
            with input_path.open("rb") as fh:
                uploaded = self.client.files.create(file=fh, purpose="batch")
            shard["input_file_id"] = uploaded.id
            batch_job = self.client.batches.create(
                input_file_id=uploaded.id,
                endpoint=endpoint,
                completion_window=cast(Literal["24h"], self.completion_window),
                metadata={"project": "analytica-mercator", "stage": stage},
            )
            shard["batch_id"] = batch_job.id
            shard["status"] = batch_job.status
            _atomic_write_json(manifest_path, manifest)
            logger.info(
                f"[{stage}] Submitted shard {shard['shard_index']} -> "
                f"batch_id={batch_job.id} ({input_path.name})."
            )

        # Phase 2: Poll until every shard reaches a terminal status
        while True:
            pending = [
                shard
                for shard in manifest["shards"]
                if shard["status"] not in _TERMINAL_BATCH_STATUSES
            ]
            if not pending:
                break

            for shard in pending:
                job = self.client.batches.retrieve(shard["batch_id"])
                shard["status"] = job.status
                shard["output_file_id"] = job.output_file_id
                shard["error_file_id"] = job.error_file_id
                counts = getattr(job, "request_counts", None)
                completed = getattr(counts, "completed", "?")
                total = getattr(counts, "total", "?")
                failed = getattr(counts, "failed", 0)
                logger.info(
                    f"[{stage}] Shard {shard['shard_index']} ({shard['batch_id']}): "
                    f"status={job.status} ({completed}/{total} done, {failed} failed)"
                )
            _atomic_write_json(manifest_path, manifest)

            still_running = any(
                shard["status"] not in _TERMINAL_BATCH_STATUSES
                for shard in manifest["shards"]
            )
            if still_running:
                self._sleep(self.poll_interval_seconds)

        # Phase 3: Download outputs and collect parsed JSONL response records
        responses: list[dict[str, Any]] = []
        for shard in manifest["shards"]:
            if shard["status"] != "completed":
                raise RuntimeError(
                    f"OpenAI Batch shard {shard['shard_index']} ({shard['batch_id']}) "
                    f"for stage '{stage}' ended with status '{shard['status']}'."
                )

            if shard.get("error_file_id"):
                err_text = self.client.files.content(shard["error_file_id"]).text
                err_lines = [ln for ln in err_text.splitlines() if ln.strip()]
                if err_lines:
                    logger.warning(
                        f"[{stage}] Shard {shard['shard_index']} reported "
                        f"{len(err_lines)} item error(s) in {shard['error_file_id']}."
                    )

            output_path = (
                Path(shard["output_path"])
                if shard.get("output_path")
                else stage_dir
                / f"{stage}_output_shard_{shard['shard_index']:03d}.jsonl"
            )
            if not output_path.exists():
                output_file_id = shard.get("output_file_id")
                if not output_file_id:
                    continue
                content_text = self.client.files.content(output_file_id).text
                output_path.write_text(content_text, encoding="utf-8")
                shard["output_path"] = str(output_path)
                _atomic_write_json(manifest_path, manifest)

            for raw_line in output_path.read_text(encoding="utf-8").splitlines():
                if raw_line.strip():
                    responses.append(json.loads(raw_line))

        return responses

    def parse_structured_batch(
        self,
        items: Sequence[tuple[str, str]],
        schema: type[SchemaT],
        *,
        stage: str,
        system_prompt: str | None = None,
    ) -> dict[str, SchemaT]:
        """Execute structured chat completions through OpenAI Batch API."""
        if not items:
            return {}

        response_format = cast(dict[str, Any], type_to_response_format_param(schema))
        lines = [
            _build_chat_jsonl_line(
                custom_id,
                prompt,
                model=self.llm_model,
                response_format=response_format,
                reasoning_effort=self.reasoning_effort,
                system_prompt=system_prompt,
            )
            for custom_id, prompt in items
        ]
        raw_responses = self._run_batch_stage(
            stage=stage,
            endpoint="/v1/chat/completions",
            lines=lines,
        )

        parsed_map: dict[str, SchemaT] = {}
        failures = 0
        for row in raw_responses:
            custom_id = str(row.get("custom_id", ""))
            response_obj = row.get("response") or {}
            status_code = response_obj.get("status_code")
            if status_code != 200:
                failures += 1
                logger.warning(
                    f"[{stage}] Batch item '{custom_id}' failed "
                    f"(status={status_code}, error={row.get('error')})."
                )
                continue
            try:
                body = response_obj["body"]
                message = body["choices"][0]["message"]
                content = message.get("content")
                if not content:
                    raise ValueError(
                        f"Empty content (refusal={message.get('refusal')})"
                    )
                parsed_map[custom_id] = schema.model_validate_json(content)
            except Exception as exc:
                failures += 1
                logger.warning(
                    f"[{stage}] Failed to parse structured batch output for "
                    f"'{custom_id}': {exc}"
                )

        if failures:
            logger.warning(
                f"[{stage}] Parsed {len(parsed_map)}/{len(items)} structured batch "
                f"items ({failures} failed)."
            )
        return parsed_map

    def embed_batch(
        self,
        items: Sequence[tuple[str, str]],
        *,
        stage: str,
    ) -> dict[str, list[float]]:
        """Execute chunked embeddings through OpenAI Batch API."""
        if not items:
            return {}

        chunk_ids: dict[str, list[str]] = {}
        lines: list[str] = []
        for chunk_idx, start in enumerate(
            range(0, len(items), self.embedding_batch_size)
        ):
            chunk = items[start : start + self.embedding_batch_size]
            chunk_key = f"emb_chunk_{chunk_idx:06d}"
            chunk_ids[chunk_key] = [cid for cid, _ in chunk]
            texts = [text for _, text in chunk]
            lines.append(
                _build_embedding_jsonl_line(
                    chunk_key,
                    texts,
                    model=self.embedding_model,
                )
            )

        raw_responses = self._run_batch_stage(
            stage=stage,
            endpoint="/v1/embeddings",
            lines=lines,
        )

        embeddings: dict[str, list[float]] = {}
        for row in raw_responses:
            chunk_key = str(row.get("custom_id", ""))
            response_obj = row.get("response") or {}
            if response_obj.get("status_code") != 200:
                logger.warning(
                    f"[{stage}] Embedding chunk '{chunk_key}' failed "
                    f"(status={response_obj.get('status_code')})."
                )
                continue
            target_ids = chunk_ids.get(chunk_key, [])
            data_items = sorted(
                response_obj["body"].get("data", []),
                key=lambda item: int(item.get("index", 0)),
            )
            for custom_id, emb_obj in zip(target_ids, data_items, strict=False):
                embeddings[custom_id] = [float(v) for v in emb_obj["embedding"]]

        logger.info(f"[{stage}] Batch embedded {len(embeddings)}/{len(items)} item(s).")
        return embeddings


def build_llm_backend(
    mode: LLMMode = "realtime",
    *,
    batch_dir: Path | None = None,
) -> LLMBackend:
    """Instantiate either a real-time or OpenAI Batch API :class:`LLMBackend`.

    Args:
        mode: Execution mode (``"realtime"`` for standard synchronous API calls,
            ``"batch"`` for asynchronous 50%-cheaper OpenAI Batch API jobs).
        batch_dir: Optional directory for Batch API JSONL manifests and outputs.

    Returns:
        Configured :class:`LLMBackend` instance.

    Raises:
        ValueError: If ``mode`` is not ``"realtime"`` or ``"batch"``.
    """
    normalized = mode.strip().lower()
    if normalized == "realtime":
        return RealtimeLLMBackend.build_default()
    if normalized == "batch":
        return OpenAIBatchLLMBackend.build_default(batch_dir=batch_dir)
    raise ValueError(f"Unsupported llm_mode {mode!r}; expected 'realtime' or 'batch'.")
