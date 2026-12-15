"""Deterministic offline test fakes implementing the MemLayer LLM interface."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import numpy as np
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from memlayer.llm import BaseLLM

T = TypeVar("T", bound=BaseModel)


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _hash_vector(text: str, dim: int) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    if float(np.linalg.norm(vec)) == 0.0:
        vec[0] = 1.0
    return vec.tolist()


def _default_for_annotation(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin is Literal:
        args = get_args(annotation)
        return args[0] if args else ""
    if origin in (Union, UnionType):
        args = get_args(annotation)
        if type(None) in args:
            return None
        for arg in args:
            return _default_for_annotation(arg)
    if origin in (list, Sequence):
        return []
    if origin is dict:
        return {}
    if isinstance(annotation, type):
        if issubclass(annotation, Enum):
            members = list(annotation)
            return members[0].value if members else None
        if issubclass(annotation, BaseModel):
            return _synthesize_model(annotation)
        if annotation is str:
            return "fake"
        if annotation is bool:
            return False
        if annotation is int:
            return 0
        if annotation is float:
            return 0.0
    return None


def _synthesize_model(schema: type[T]) -> T:
    hints = get_type_hints(schema)
    payload: dict[str, Any] = {}
    for name, field in schema.model_fields.items():
        if field.default is not PydanticUndefined:
            continue
        if field.default_factory is not None:
            continue
        annotation = hints.get(name, field.annotation)
        payload[name] = _default_for_annotation(annotation)
    return schema.model_validate(payload)


class FakeLLM(BaseLLM):
    """Offline deterministic LLM double with the same interface and disk cache as :class:`LLM`."""

    def __init__(
        self,
        *,
        chat_model: str = "fake-chat-model",
        embed_model: str = "fake-embed-model",
        embed_dim: int = 1536,
        cache_dir: Path | str | None = None,
        embed_batch_size: int = 64,
        json_responder: Callable[[str, str, type[BaseModel]], BaseModel] | None = None,
        text_responder: Callable[[str, str], str] | None = None,
        json_responses: Sequence[BaseModel] | None = None,
        text_responses: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            chat_model=chat_model,
            embed_model=embed_model,
            embed_dim=embed_dim,
            cache_dir=cache_dir,
            embed_batch_size=embed_batch_size,
        )
        self._json_responder = json_responder
        self._text_responder = text_responder
        self._json_queue: deque[BaseModel] = deque(json_responses or ())
        self._text_queue: deque[str] = deque(text_responses or ())
        self.raw_chat_calls: int = 0
        self.raw_embed_calls: int = 0
        self.call_history: list[dict[str, Any]] = []

    def _raw_chat_json(self, system: str, user: str, schema: type[T]) -> tuple[T, int, int]:
        self.raw_chat_calls += 1
        self.call_history.append(
            {"op": "chat_json", "system": system, "user": user, "schema": schema.__name__}
        )
        if self._json_queue:
            result = self._json_queue.popleft()
            if not isinstance(result, schema):
                result = schema.model_validate(result.model_dump())
        elif self._json_responder is not None:
            raw = self._json_responder(system, user, schema)
            result = raw if isinstance(raw, schema) else schema.model_validate(raw.model_dump())
        else:
            result = _synthesize_model(schema)

        prompt_tokens = _approx_tokens(system) + _approx_tokens(user)
        completion_tokens = _approx_tokens(result.model_dump_json())
        return result, prompt_tokens, completion_tokens

    def _raw_chat_text(self, system: str, user: str) -> tuple[str, int, int]:
        self.raw_chat_calls += 1
        self.call_history.append({"op": "chat_text", "system": system, "user": user})
        if self._text_queue:
            text = self._text_queue.popleft()
        elif self._text_responder is not None:
            text = self._text_responder(system, user)
        else:
            text = f"[fake:{self.chat_model}] {user}"

        prompt_tokens = _approx_tokens(system) + _approx_tokens(user)
        completion_tokens = _approx_tokens(text)
        return text, prompt_tokens, completion_tokens

    def _raw_embed_batch(self, texts: list[str]) -> tuple[Sequence[Sequence[float]], int]:
        self.raw_embed_calls += 1
        self.call_history.append({"op": "embed", "texts": list(texts)})
        vectors = [_hash_vector(text, self.embed_dim) for text in texts]
        embed_tokens = sum(_approx_tokens(text) for text in texts)
        return vectors, embed_tokens
