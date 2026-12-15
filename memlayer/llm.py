"""OpenAI LLM and embedding wrapper with structured outputs, retries, caching, and usage."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

import numpy as np
from openai import (
    APIConnectionError,
    APIStatusError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from memlayer.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

logger = logging.getLogger(__name__)


@dataclass
class UsageStats:
    """Cumulative token and call counters.

    `prompt_tokens`/`completion_tokens`/`embedding_tokens` count only uncached (billed) calls.
    The `all_*` counters also include tokens replayed from the disk cache, so they measure the
    workload a cold run would need regardless of cache state. Cache entries written before
    usage was stored are estimated at ~4 characters per token.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_tokens: int = 0
    all_prompt_tokens: int = 0
    all_completion_tokens: int = 0
    all_embedding_tokens: int = 0
    chat_calls: int = 0
    embed_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    @property
    def total_tokens(self) -> int:
        """Return total uncached tokens consumed across chat and embeddings."""
        return self.prompt_tokens + self.completion_tokens + self.embedding_tokens

    @property
    def all_total_tokens(self) -> int:
        """Return total tokens across cached and uncached calls."""
        return self.all_prompt_tokens + self.all_completion_tokens + self.all_embedding_tokens

    def reset(self) -> None:
        """Reset all counters to zero."""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.embedding_tokens = 0
        self.all_prompt_tokens = 0
        self.all_completion_tokens = 0
        self.all_embedding_tokens = 0
        self.chat_calls = 0
        self.embed_calls = 0
        self.cache_hits = 0
        self.cache_misses = 0


@runtime_checkable
class LLMProtocol(Protocol):
    """Protocol shared by the live OpenAI wrapper and offline test fakes."""

    @property
    def usage(self) -> UsageStats: ...

    def reset_usage(self) -> None: ...

    def chat_json(self, system: str, user: str, schema: type[T]) -> T: ...

    def chat_text(self, system: str, user: str) -> str: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


def normalize_l2(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float array row-wise and return `np.float32`."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for text with no recorded usage."""
    return max(1, round(len(text) / 4)) if text else 0


def compute_cache_key(model: str, payload: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest for `(model, payload)`."""
    canonical = json.dumps(
        {"model": model, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DiskCache:
    """Content-addressed JSON disk cache using atomic writes."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Read a cached entry if present and valid JSON, else return `None`."""
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        """Atomically write a JSON-serializable dict entry to disk."""
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(value, fh, ensure_ascii=False, separators=(",", ":"))
            os.replace(tmp_name, path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


class BaseLLM(ABC):
    """Shared disk caching, L2 normalization, batching, and token accounting."""

    def __init__(
        self,
        *,
        chat_model: str,
        embed_model: str,
        embed_dim: int = 1536,
        cache_dir: Path | str | None = Path(".cache"),
        embed_batch_size: int = 64,
    ) -> None:
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        if embed_batch_size < 1:
            raise ValueError(f"embed_batch_size must be >= 1, got {embed_batch_size}")

        self.chat_model = chat_model
        self.embed_model = embed_model
        self.embed_dim = embed_dim
        self.embed_batch_size = embed_batch_size
        self.cache = DiskCache(cache_dir) if cache_dir is not None else None
        self._usage = UsageStats()

    @property
    def usage(self) -> UsageStats:
        """Return cumulative token and cache usage counters."""
        return self._usage

    def reset_usage(self) -> None:
        """Reset all usage counters to zero."""
        self._usage.reset()

    def _count_billed_chat(self, prompt_tokens: int, completion_tokens: int) -> None:
        self._usage.chat_calls += 1
        self._usage.prompt_tokens += prompt_tokens
        self._usage.completion_tokens += completion_tokens
        self._usage.all_prompt_tokens += prompt_tokens
        self._usage.all_completion_tokens += completion_tokens

    def _count_cached_chat(
        self, cached: dict[str, Any], system: str, user: str, output: str
    ) -> None:
        usage = cached.get("usage")
        if isinstance(usage, dict):
            self._usage.all_prompt_tokens += int(usage.get("prompt", 0))
            self._usage.all_completion_tokens += int(usage.get("completion", 0))
        else:
            self._usage.all_prompt_tokens += estimate_tokens(system) + estimate_tokens(user)
            self._usage.all_completion_tokens += estimate_tokens(output)

    def chat_json(self, system: str, user: str, schema: type[T]) -> T:
        """Run a temperature-0 structured chat completion returning a validated `schema`."""
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError(f"schema must be a Pydantic BaseModel subclass, got {schema!r}")
        if not self.chat_model:
            raise ValueError("OPENAI_CHAT_MODEL must be configured before calling chat_json().")

        payload = {
            "op": "chat_json",
            "temperature": 0,
            "system": system,
            "user": user,
            "schema_name": schema.__name__,
            "schema": schema.model_json_schema(),
        }
        key = compute_cache_key(self.chat_model, payload)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None and "value" in cached:
                self._usage.cache_hits += 1
                self._count_cached_chat(cached, system, user, json.dumps(cached["value"]))
                return schema.model_validate(cached["value"])

        self._usage.cache_misses += 1
        parsed, prompt_tokens, completion_tokens = self._raw_chat_json(system, user, schema)
        self._count_billed_chat(prompt_tokens, completion_tokens)

        if self.cache is not None:
            self.cache.set(
                key,
                {
                    "value": parsed.model_dump(mode="json"),
                    "usage": {"prompt": prompt_tokens, "completion": completion_tokens},
                },
            )
        return parsed

    def chat_text(self, system: str, user: str) -> str:
        """Run a temperature-0 plain-text chat completion."""
        if not self.chat_model:
            raise ValueError("OPENAI_CHAT_MODEL must be configured before calling chat_text().")

        payload = {
            "op": "chat_text",
            "temperature": 0,
            "system": system,
            "user": user,
        }
        key = compute_cache_key(self.chat_model, payload)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None and isinstance(cached.get("text"), str):
                self._usage.cache_hits += 1
                self._count_cached_chat(cached, system, user, cached["text"])
                return cached["text"]

        self._usage.cache_misses += 1
        text, prompt_tokens, completion_tokens = self._raw_chat_text(system, user)
        self._count_billed_chat(prompt_tokens, completion_tokens)

        if self.cache is not None:
            self.cache.set(
                key,
                {"text": text, "usage": {"prompt": prompt_tokens, "completion": completion_tokens}},
            )
        return text

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts in batches and return `(len(texts), embed_dim)` L2-normalized float32."""
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        if not self.embed_model:
            raise ValueError("OPENAI_EMBED_MODEL must be configured before calling embed().")

        results: list[np.ndarray | None] = [None] * len(texts)
        missing_indices_by_text: dict[str, list[int]] = {}
        key_by_text: dict[str, str] = {}

        for idx, text in enumerate(texts):
            key = key_by_text.get(text)
            if key is None:
                key = compute_cache_key(
                    self.embed_model,
                    {"op": "embed", "embed_dim": self.embed_dim, "text": text},
                )
                key_by_text[text] = key

            if self.cache is not None:
                cached = self.cache.get(key)
                if cached is not None and isinstance(cached.get("vector"), list):
                    vec = np.asarray(cached["vector"], dtype=np.float32)
                    if vec.shape == (self.embed_dim,):
                        self._usage.cache_hits += 1
                        cached_tokens = cached.get("tokens")
                        self._usage.all_embedding_tokens += (
                            int(cached_tokens)
                            if isinstance(cached_tokens, int)
                            else estimate_tokens(text)
                        )
                        results[idx] = vec
                        continue

            self._usage.cache_misses += 1
            missing_indices_by_text.setdefault(text, []).append(idx)

        missing_texts = list(missing_indices_by_text.keys())
        for start in range(0, len(missing_texts), self.embed_batch_size):
            batch = missing_texts[start : start + self.embed_batch_size]
            raw_vectors, embed_tokens = self._raw_embed_batch(batch)
            if len(raw_vectors) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings, received {len(raw_vectors)}"
                )
            norm_batch = normalize_l2(np.asarray(raw_vectors, dtype=np.float32))
            if norm_batch.shape != (len(batch), self.embed_dim):
                raise ValueError(
                    f"Embedding dimension mismatch: expected {(len(batch), self.embed_dim)}, "
                    f"got {norm_batch.shape}"
                )

            self._usage.embed_calls += 1
            self._usage.embedding_tokens += embed_tokens
            batch_chars = sum(len(t) for t in batch) or 1

            for text, vec in zip(batch, norm_batch, strict=True):
                # The API reports tokens per batch; apportion them by text length.
                text_tokens = max(1, round(embed_tokens * len(text) / batch_chars))
                repeats = len(missing_indices_by_text[text])
                self._usage.all_embedding_tokens += text_tokens * repeats
                if self.cache is not None:
                    self.cache.set(
                        key_by_text[text], {"vector": vec.tolist(), "tokens": text_tokens}
                    )
                for target_idx in missing_indices_by_text[text]:
                    results[target_idx] = vec

        return np.vstack([vec for vec in results if vec is not None]).astype(
            np.float32, copy=False
        )

    @abstractmethod
    def _raw_chat_json(self, system: str, user: str, schema: type[T]) -> tuple[T, int, int]:
        """Execute uncached structured completion -> (model, prompt_tokens, completion_tokens)."""

    @abstractmethod
    def _raw_chat_text(self, system: str, user: str) -> tuple[str, int, int]:
        """Execute uncached text completion; return `(text, prompt_tokens, completion_tokens)`."""

    @abstractmethod
    def _raw_embed_batch(self, texts: list[str]) -> tuple[Sequence[Sequence[float]], int]:
        """Execute uncached embedding batch; return `(vectors, embedding_tokens)`."""


def _is_retryable_openai_error(exc: BaseException) -> bool:
    """Return True for transient OpenAI network, rate-limit, and 5xx errors."""
    if isinstance(exc, (APIConnectionError, RateLimitError, InternalServerError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


_UNSET = object()


class LLM(BaseLLM):
    """Production OpenAI client wrapper implementing `chat_json`, `chat_text`, and `embed`."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: OpenAI | None = None,
        cache_dir: Path | str | None | object = _UNSET,
        embed_batch_size: int = 64,
        max_attempts: int = 4,
        retry_initial_wait: float = 0.5,
        retry_max_wait: float = 16.0,
    ) -> None:
        cfg = settings or get_settings()
        resolved_cache_dir = cfg.cache_dir if cache_dir is _UNSET else cache_dir
        super().__init__(
            chat_model=cfg.openai_chat_model,
            embed_model=cfg.openai_embed_model,
            embed_dim=cfg.embed_dim,
            cache_dir=resolved_cache_dir,  # type: ignore[arg-type]
            embed_batch_size=embed_batch_size,
        )
        self._settings = cfg
        self._client = client
        self._embed_client: OpenAI | None = None
        self._max_attempts = max_attempts
        self._retry_initial_wait = retry_initial_wait
        self._retry_max_wait = retry_max_wait

    def _get_client(self) -> OpenAI:
        if self._client is None:
            if not self._settings.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY must be configured before making OpenAI API calls."
                )
            base_url = self._settings.openai_base_url.strip() or None
            self._client = OpenAI(api_key=self._settings.openai_api_key, base_url=base_url)
        return self._client

    def _get_embed_client(self) -> OpenAI:
        custom_key = self._settings.openai_embed_api_key.strip()
        custom_url = self._settings.openai_embed_base_url.strip()
        if not custom_key and not custom_url:
            return self._get_client()
        if self._embed_client is None:
            api_key = custom_key or self._settings.openai_api_key
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY or OPENAI_EMBED_API_KEY must be configured for embeddings."
                )
            base_url = custom_url or self._settings.openai_base_url.strip() or None
            self._embed_client = OpenAI(api_key=api_key, base_url=base_url)
        return self._embed_client

    def _chat_models(self) -> list[str]:
        """Primary chat model first, then OPENAI_CHAT_FALLBACK_MODELS (deduplicated)."""
        models = [self.chat_model]
        for name in self._settings.openai_chat_fallback_models.split(","):
            name = name.strip()
            if name and name not in models:
                models.append(name)
        return models

    def _with_model_fallback(self, call: Callable[[str], R]) -> R:
        """Run `call(model)` on each configured model until one is not rate-limited.

        Works with any OpenAI-compatible provider (Groq, OpenRouter, ...): each model has
        already had its own retries; only a rate limit moves on to the next model.
        """
        models = self._chat_models()
        for i, model in enumerate(models):
            try:
                return call(model)
            except RateLimitError:
                if i == len(models) - 1:
                    raise
                logger.warning("Chat model %s is rate-limited; falling back to %s",
                               model, models[i + 1])
        raise AssertionError("unreachable")

    def _run_with_retry(self, fn: Any) -> Any:
        retrying = retry(
            retry=retry_if_exception(_is_retryable_openai_error),
            wait=wait_exponential_jitter(
                multiplier=self._retry_initial_wait,
                max=self._retry_max_wait,
                jitter=min(1.0, self._retry_max_wait),
            ),
            stop=stop_after_attempt(self._max_attempts),
            reraise=True,
        )
        return retrying(fn)()

    @staticmethod
    def _strip_json_fences(raw: str) -> str:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        return text

    def _raw_chat_json_fallback(
        self, client: OpenAI, model: str, system: str, user: str, schema: type[T]
    ) -> tuple[T, int, int]:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        fallback_sys = (
            f"{system}\n\n"
            "Return ONLY valid JSON matching this JSON schema (no markdown fences):\n"
            f"{schema_json}"
        )
        messages = [
            {"role": "system", "content": fallback_sys},
            {"role": "user", "content": user},
        ]
        response = self._run_with_retry(
            lambda: client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                response_format={"type": "json_object"},
                temperature=0,
            )
        )
        content = self._strip_json_fences(response.choices[0].message.content or "")
        parsed = schema.model_validate_json(content)
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage is not None else 0
        completion_tokens = usage.completion_tokens if usage is not None else 0
        return parsed, prompt_tokens, completion_tokens

    def _raw_chat_json(self, system: str, user: str, schema: type[T]) -> tuple[T, int, int]:
        return self._with_model_fallback(
            lambda model: self._raw_chat_json_model(model, system, user, schema)
        )

    def _raw_chat_json_model(
        self, model: str, system: str, user: str, schema: type[T]
    ) -> tuple[T, int, int]:
        client = self._get_client()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        use_custom_base = bool(self._settings.openai_base_url.strip())
        try:
            response = self._run_with_retry(
                lambda: client.chat.completions.parse(
                    model=model,
                    messages=messages,  # type: ignore[arg-type]
                    response_format=schema,
                    temperature=0,
                )
            )
        except BadRequestError:
            if not use_custom_base:
                raise
            return self._raw_chat_json_fallback(client, model, system, user, schema)
        except APIStatusError as exc:
            if not use_custom_base or exc.status_code not in (400, 422):
                raise
            return self._raw_chat_json_fallback(client, model, system, user, schema)

        message = response.choices[0].message
        if message.refusal:
            raise RuntimeError(f"OpenAI refused structured response: {message.refusal}")
        if message.parsed is None:
            if use_custom_base and message.content:
                cleaned = self._strip_json_fences(message.content)
                parsed = schema.model_validate_json(cleaned)
                usage = response.usage
                return (
                    parsed,
                    usage.prompt_tokens if usage is not None else 0,
                    usage.completion_tokens if usage is not None else 0,
                )
            raise RuntimeError("OpenAI returned no parsed structured response.")

        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage is not None else 0
        completion_tokens = usage.completion_tokens if usage is not None else 0
        return message.parsed, prompt_tokens, completion_tokens

    def _raw_chat_text(self, system: str, user: str) -> tuple[str, int, int]:
        return self._with_model_fallback(
            lambda model: self._raw_chat_text_model(model, system, user)
        )

    def _raw_chat_text_model(self, model: str, system: str, user: str) -> tuple[str, int, int]:
        client = self._get_client()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        response = self._run_with_retry(
            lambda: client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0,
            )
        )
        message = response.choices[0].message
        if getattr(message, "refusal", None):
            raise RuntimeError(f"OpenAI refused text response: {message.refusal}")

        text = message.content or ""
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage is not None else 0
        completion_tokens = usage.completion_tokens if usage is not None else 0
        return text, prompt_tokens, completion_tokens

    def _raw_embed_batch(self, texts: list[str]) -> tuple[Sequence[Sequence[float]], int]:
        client = self._get_embed_client()
        kwargs: dict[str, Any] = {
            "model": self.embed_model,
            "input": texts,
        }
        if "text-embedding-3" in self.embed_model:
            kwargs["dimensions"] = self.embed_dim

        response = self._run_with_retry(lambda: client.embeddings.create(**kwargs))
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [item.embedding for item in ordered]
        usage = response.usage
        embed_tokens = usage.prompt_tokens if usage is not None else 0
        return vectors, embed_tokens
