"""Tests for configuration, disk caching, FakeLLM, retry logic, and live OpenAI smoke check."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
from openai import BadRequestError, RateLimitError
from pydantic import BaseModel

from memlayer.config import Settings, get_settings
from memlayer.llm import LLM, LLMProtocol
from tests.fakes import FakeLLM


class FactPayload(BaseModel):
    subject: str
    value: str
    confidence: float


class AltPayload(BaseModel):
    subject: str
    value: str
    extra_flag: bool


def test_settings_loads_from_env_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "OPENAI_API_KEY=sk-dotenv-key",
                "OPENAI_CHAT_MODEL=dotenv-chat",
                "OPENAI_EMBED_MODEL=dotenv-embed",
                "DB_PATH=custom.db",
                "CACHE_DIR=.custom_cache",
                "EMBED_DIM=512",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for var in (
        "OPENAI_API_KEY",
        "OPENAI_CHAT_MODEL",
        "OPENAI_EMBED_MODEL",
        "DB_PATH",
        "CACHE_DIR",
        "EMBED_DIM",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = get_settings()
    assert cfg.openai_api_key == "sk-dotenv-key"
    assert cfg.openai_chat_model == "dotenv-chat"
    assert cfg.openai_embed_model == "dotenv-embed"
    assert cfg.db_path == Path("custom.db")
    assert cfg.cache_dir == Path(".custom_cache")
    assert cfg.embed_dim == 512


def test_llm_requires_configured_models(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="sk-test",
        openai_chat_model="",
        openai_embed_model="",
        cache_dir=tmp_path,
    )
    llm = LLM(cfg)
    with pytest.raises(ValueError, match="OPENAI_CHAT_MODEL"):
        llm.chat_json("sys", "usr", FactPayload)
    with pytest.raises(ValueError, match="OPENAI_CHAT_MODEL"):
        llm.chat_text("sys", "usr")
    with pytest.raises(ValueError, match="OPENAI_EMBED_MODEL"):
        llm.embed(["hello"])


def test_fake_llm_protocol_and_deterministic_embeddings() -> None:
    fake_a = FakeLLM(embed_dim=64)
    fake_b = FakeLLM(embed_dim=64)

    assert isinstance(fake_a, LLMProtocol)
    assert fake_a.embed([]).shape == (0, 64)
    assert fake_a.embed([]).dtype == np.float32

    vecs_a = fake_a.embed(["alpha", "beta", "alpha"])
    vecs_b = fake_b.embed(["alpha", "beta", "alpha"])

    assert vecs_a.shape == (3, 64)
    assert vecs_a.dtype == np.float32
    norms = np.linalg.norm(vecs_a, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert np.allclose(vecs_a[0], vecs_a[2])
    assert not np.allclose(vecs_a[0], vecs_a[1])
    assert np.allclose(vecs_a, vecs_b)


def test_cache_hit_avoids_second_call_chat_json(tmp_path: Path) -> None:
    def responder(_s: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is AltPayload:
            return AltPayload(subject="user", value=user, extra_flag=True)
        return FactPayload(subject="user", value=user, confidence=0.95)

    fake = FakeLLM(
        cache_dir=tmp_path,
        json_responder=responder,
    )

    first = fake.chat_json("extract", "lives in Tokyo", FactPayload)
    tokens_after_first = fake.usage.total_tokens

    assert first == FactPayload(subject="user", value="lives in Tokyo", confidence=0.95)
    assert fake.raw_chat_calls == 1
    assert fake.usage.chat_calls == 1
    assert fake.usage.cache_misses == 1
    assert fake.usage.cache_hits == 0
    assert tokens_after_first > 0

    # Identical call must hit disk cache and skip underlying raw call
    second = fake.chat_json("extract", "lives in Tokyo", FactPayload)
    assert second == first
    assert fake.raw_chat_calls == 1
    assert fake.usage.chat_calls == 1
    assert fake.usage.cache_hits == 1
    assert fake.usage.total_tokens == tokens_after_first

    # Separate FakeLLM instance sharing the same cache_dir must also hit disk cache
    fake_reloaded = FakeLLM(cache_dir=tmp_path)
    third = fake_reloaded.chat_json("extract", "lives in Tokyo", FactPayload)
    assert third == first
    assert fake_reloaded.raw_chat_calls == 0
    assert fake_reloaded.usage.cache_hits == 1
    assert fake_reloaded.usage.total_tokens == 0

    # Different schema or model must miss cache
    alt = fake.chat_json("extract", "lives in Tokyo", AltPayload)
    assert isinstance(alt, AltPayload)
    assert fake.raw_chat_calls == 2


def test_cache_hit_avoids_second_call_chat_text(tmp_path: Path) -> None:
    fake = FakeLLM(
        cache_dir=tmp_path,
        text_responder=lambda _s, user: f"answer:{user}",
    )

    first = fake.chat_text("sys", "hello")
    second = fake.chat_text("sys", "hello")
    third = fake.chat_text("sys", "world")

    assert first == "answer:hello"
    assert second == first
    assert third == "answer:world"
    assert fake.raw_chat_calls == 2
    assert fake.usage.chat_calls == 2
    assert fake.usage.cache_hits == 1
    assert fake.usage.cache_misses == 2


def test_cache_hit_avoids_second_call_embed_and_batches(tmp_path: Path) -> None:
    fake = FakeLLM(embed_dim=32, cache_dir=tmp_path, embed_batch_size=2)

    batch1 = fake.embed(["one", "two", "three"])
    assert batch1.shape == (3, 32)
    assert fake.raw_embed_calls == 2  # batches of [one, two] and [three]
    assert fake.usage.embed_calls == 2
    tokens_after_first = fake.usage.embedding_tokens
    assert tokens_after_first > 0

    # "two" hits cache; only "four" requires a raw embed call
    batch2 = fake.embed(["two", "four"])
    assert batch2.shape == (2, 32)
    assert np.allclose(batch2[0], batch1[1])
    assert fake.raw_embed_calls == 3
    assert fake.usage.cache_hits == 1
    assert fake.usage.embedding_tokens > tokens_after_first

    # Repeating all four items hits cache for every entry
    tokens_before_cached = fake.usage.embedding_tokens
    batch3 = fake.embed(["one", "two", "three", "four"])
    assert fake.raw_embed_calls == 3
    assert fake.usage.cache_hits == 5
    assert fake.usage.embedding_tokens == tokens_before_cached
    assert np.allclose(batch3[:3], batch1)
    assert np.allclose(batch3[3], batch2[1])


def test_usage_reset() -> None:
    fake = FakeLLM(embed_dim=16)
    fake.chat_text("sys", "hi")
    fake.embed(["a"])
    assert fake.usage.total_tokens > 0
    fake.reset_usage()
    assert fake.usage.total_tokens == 0
    assert fake.usage.chat_calls == 0
    assert fake.usage.embed_calls == 0
    assert fake.usage.cache_hits == 0
    assert fake.usage.cache_misses == 0


def test_llm_retries_transient_error_and_parses_structured_output(tmp_path: Path) -> None:
    class StubCompletions:
        def __init__(self) -> None:
            self.calls = 0
            self.last_kwargs: dict[str, object] = {}

        def parse(self, **kwargs: object) -> SimpleNamespace:
            self.calls += 1
            self.last_kwargs = kwargs
            if self.calls == 1:
                req = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
                resp = httpx2.Response(429, request=req)
                raise RateLimitError("rate limited", response=resp, body=None)
            msg = SimpleNamespace(
                parsed=FactPayload(subject="alice", value="tea", confidence=0.9),
                refusal=None,
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8),
            )

        def create(self, **kwargs: object) -> SimpleNamespace:
            req = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
            resp = httpx2.Response(400, request=req)
            raise BadRequestError("bad request", response=resp, body=None)

    stub_completions = StubCompletions()
    stub_client = SimpleNamespace(
        chat=SimpleNamespace(completions=stub_completions),
        embeddings=SimpleNamespace(),
    )
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="sk-test",
        openai_chat_model="test-chat-model",
        openai_embed_model="test-embed-model",
        cache_dir=tmp_path,
    )
    llm = LLM(
        cfg,
        client=stub_client,  # type: ignore[arg-type]
        retry_initial_wait=0.0,
        retry_max_wait=0.01,
    )

    out = llm.chat_json("sys", "Alice likes tea", FactPayload)
    assert out == FactPayload(subject="alice", value="tea", confidence=0.9)
    assert stub_completions.calls == 2
    assert stub_completions.last_kwargs["temperature"] == 0
    assert stub_completions.last_kwargs["response_format"] is FactPayload
    assert llm.usage.prompt_tokens == 12
    assert llm.usage.completion_tokens == 8

    # Non-retryable 400 BadRequestError fails immediately without retrying
    with pytest.raises(BadRequestError):
        llm.chat_text("sys", "fail")


def test_llm_chat_text_and_embed_client_paths(tmp_path: Path) -> None:
    class StubCompletions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            msg = SimpleNamespace(content="hello back", refusal=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
            )

    class StubEmbeddings:
        def create(self, **kwargs: object) -> SimpleNamespace:
            # Return out-of-order indices to ensure sorting by index works
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.0, 3.0, 4.0, 0.0]),
                    SimpleNamespace(index=0, embedding=[3.0, 0.0, 0.0, 4.0]),
                ],
                usage=SimpleNamespace(prompt_tokens=7),
            )

    stub_client = SimpleNamespace(
        chat=SimpleNamespace(completions=StubCompletions()),
        embeddings=StubEmbeddings(),
    )
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="sk-test",
        openai_chat_model="test-chat-model",
        openai_embed_model="text-embedding-3-small",
        embed_dim=4,
        cache_dir=tmp_path,
    )
    llm = LLM(cfg, client=stub_client)  # type: ignore[arg-type]

    assert llm.chat_text("sys", "hi") == "hello back"
    vecs = llm.embed(["first", "second"])
    assert vecs.shape == (2, 4)
    assert vecs.dtype == np.float32
    assert np.allclose(vecs[0], [0.6, 0.0, 0.0, 0.8])
    assert np.allclose(vecs[1], [0.0, 0.6, 0.8, 0.0])
    assert llm.usage.embedding_tokens == 7
    assert llm.usage.total_tokens == 15


@pytest.mark.live
def test_live_openai_smoke(tmp_path: Path) -> None:
    class SmokeEcho(BaseModel):
        topic: str
        ok: bool

    cfg = get_settings()
    if not cfg.openai_api_key:
        pytest.fail("OPENAI_API_KEY must be set in .env to run live tests.")
    if not cfg.openai_chat_model:
        pytest.fail("OPENAI_CHAT_MODEL must be set in .env to run live tests.")
    if not cfg.openai_embed_model:
        pytest.fail("OPENAI_EMBED_MODEL must be set in .env to run live tests.")

    llm = LLM(cfg, cache_dir=tmp_path)

    parsed = llm.chat_json(
        "Return a structured confirmation.",
        "Topic is memory, ok is true.",
        SmokeEcho,
    )
    assert isinstance(parsed, SmokeEcho)
    assert parsed.ok is True

    reply = llm.chat_text("Reply briefly.", "Say pong.")
    assert isinstance(reply, str) and len(reply.strip()) > 0

    vecs = llm.embed(["MemLayer live smoke test"])
    assert vecs.shape == (1, cfg.embed_dim)
    assert vecs.dtype == np.float32
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-4)
    assert llm.usage.total_tokens > 0


def test_cache_hits_still_count_toward_all_call_tokens(tmp_path: Path) -> None:
    fake = FakeLLM(cache_dir=tmp_path)
    fake.chat_text("answer", "where do I live?")
    fake.embed(["hello world"])
    billed = fake.usage.total_tokens
    assert billed > 0
    assert fake.usage.all_total_tokens == billed

    # A fresh instance served entirely from cache bills nothing but replays the same workload.
    reloaded = FakeLLM(cache_dir=tmp_path)
    reloaded.chat_text("answer", "where do I live?")
    reloaded.embed(["hello world"])
    assert reloaded.raw_chat_calls == 0
    assert reloaded.usage.total_tokens == 0
    assert reloaded.usage.all_total_tokens == billed


def test_openrouter_base_url_json_fallback_and_embed_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_clients: list[dict[str, object]] = []

    class StubCompletions:
        def __init__(self) -> None:
            self.create_kwargs: dict[str, object] = {}

        def parse(self, **kwargs: object) -> SimpleNamespace:
            import httpx

            req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
            resp = httpx.Response(400, request=req)
            raise BadRequestError("json_schema not supported", response=resp, body=None)

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.create_kwargs = kwargs
            msg = SimpleNamespace(
                content='```json\n{"subject": "user", "value": "pune", "confidence": 0.95}\n```',
                refusal=None,
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=6),
            )

    class StubEmbeddings:
        def __init__(self) -> None:
            self.last_kwargs: dict[str, object] = {}

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.last_kwargs = kwargs
            return SimpleNamespace(
                data=[SimpleNamespace(index=0, embedding=[3.0, 4.0])],
                usage=SimpleNamespace(prompt_tokens=4),
            )

    stub_completions = StubCompletions()
    stub_embeddings = StubEmbeddings()

    def fake_openai_cls(*, api_key: str, base_url: str | None = None) -> SimpleNamespace:
        created_clients.append({"api_key": api_key, "base_url": base_url})
        return SimpleNamespace(
            chat=SimpleNamespace(completions=stub_completions),
            embeddings=stub_embeddings,
        )

    monkeypatch.setattr("memlayer.llm.OpenAI", fake_openai_cls)

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key="sk-or-test",
        openai_base_url="https://openrouter.ai/api/v1",
        openai_chat_model="meta-llama/llama-3.3-70b-instruct:free",
        openai_embed_model="baai/bge-m3",
        openai_embed_api_key="sk-embed-test",
        openai_embed_base_url="https://openrouter.ai/api/v1",
        embed_dim=2,
        cache_dir=tmp_path,
    )
    llm = LLM(cfg)

    parsed = llm.chat_json("sys", "user lives in Pune", FactPayload)
    assert parsed == FactPayload(subject="user", value="pune", confidence=0.95)
    assert stub_completions.create_kwargs["response_format"] == {"type": "json_object"}
    assert created_clients[0] == {
        "api_key": "sk-or-test",
        "base_url": "https://openrouter.ai/api/v1",
    }

    vecs = llm.embed(["pune"])
    assert vecs.shape == (1, 2)
    assert "dimensions" not in stub_embeddings.last_kwargs
    assert created_clients[1] == {
        "api_key": "sk-embed-test",
        "base_url": "https://openrouter.ai/api/v1",
    }


def test_chat_falls_back_to_next_model_when_rate_limited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from openai import RateLimitError

    tried: list[str] = []
    limited = {"a"}

    class StubCompletions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            model = str(kwargs["model"])
            tried.append(model)
            assert "extra_body" not in kwargs
            if model in limited:
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                raise RateLimitError(
                    "per-day limit", response=httpx.Response(429, request=req), body=None
                )
            msg = SimpleNamespace(content=f"answer from {model}", refusal=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    def fake_openai_cls(*, api_key: str, base_url: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(chat=SimpleNamespace(completions=StubCompletions()))

    monkeypatch.setattr("memlayer.llm.OpenAI", fake_openai_cls)

    def make(fallbacks: str, sub: str) -> LLM:
        return LLM(
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                openai_api_key="k",
                openai_base_url="https://api.groq.com/openai/v1",
                openai_chat_model="a",
                openai_embed_model="e",
                openai_chat_fallback_models=fallbacks,
                cache_dir=tmp_path / sub,
            ),
            max_attempts=1,
        )

    # Rate-limited primary falls through to the first available fallback.
    assert make(" b , a,c ", "one").chat_text("sys", "x") == "answer from b"
    assert tried == ["a", "b"]

    # Every model limited: the rate-limit error surfaces (API maps it to HTTP 503).
    limited.update({"b", "c"})
    tried.clear()
    with pytest.raises(RateLimitError):
        make("b,c", "two").chat_text("sys", "y")
    assert tried == ["a", "b", "c"]
