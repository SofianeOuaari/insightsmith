"""Provider, config and router tests.

Every HTTP exchange goes through ``httpx.MockTransport`` with a recorded response
body, so nothing here touches the network — no live calls in CI, and no vcrpy
dependency either, since httpx ships the mock transport.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from insightsmith.config import ROLES, config_path, ensure_config, load_config
from insightsmith.errors import BudgetError, ConfigError, ProviderError
from insightsmith.llm.base import Capabilities, Completion, Message, Usage
from insightsmith.llm.ollama import OllamaProvider
from insightsmith.llm.openai_compat import BACKENDS, OpenAICompatProvider
from insightsmith.llm.registry import build_provider, is_local_model, split_model
from insightsmith.llm.router import Router, Strategy, extract_json

# --------------------------------------------------------------------------- #
# recorded response bodies
# --------------------------------------------------------------------------- #

OPENAI_REPLY: dict[str, Any] = {
    "model": "gpt-4o-mini",
    "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
}

OPENAI_TOOL_REPLY: dict[str, Any] = {
    "model": "gpt-4o-mini",
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "respond",
                            "arguments": '{"question": "why", "effort": 2}',
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 20, "completion_tokens": 8},
}

# Shape verified against a running Ollama.
OLLAMA_SHOW_TOOLS: dict[str, Any] = {
    "capabilities": ["completion", "tools", "thinking"],
    "details": {"parameter_size": "8.2B", "quantization_level": "Q4_K_M"},
    "model_info": {
        "qwen3.block_count": 36,
        "qwen3.attention.head_count_kv": 8,
        "qwen3.context_length": 40960,
    },
}
OLLAMA_SHOW_NO_TOOLS: dict[str, Any] = {
    "capabilities": ["completion"],
    "model_info": {"llama.context_length": 8192},
}
# qwen3:8b really does report this; verified against a running Ollama.
OLLAMA_SHOW_THINKING: dict[str, Any] = {
    "capabilities": ["completion", "tools", "thinking"],
    "model_info": {"qwen3.context_length": 40960},
}
OLLAMA_TAGS: dict[str, Any] = {"models": [{"name": "qwen3:8b"}, {"name": "mistral:latest"}]}


_OPEN_CLIENTS: list[httpx.Client] = []


@pytest.fixture(autouse=True)
def _close_clients():
    """Close every stub client.

    A leaked httpx.Client surfaces as an unraisable exception during GC, which
    filterwarnings=error then reports against whichever unrelated test happened
    to be running — the same trap the sqlite fixture fell into.
    """
    yield
    while _OPEN_CLIENTS:
        _OPEN_CLIENTS.pop().close()


def _transport(handler) -> httpx.Client:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    _OPEN_CLIENTS.append(client)
    return client


def _always(body: dict[str, Any], status: int = 200) -> httpx.Client:
    return _transport(lambda _: httpx.Response(status, json=body))


# --------------------------------------------------------------------------- #
# model references
# --------------------------------------------------------------------------- #


def test_split_model_splits_on_the_first_slash_only() -> None:
    """openrouter models keep their vendor prefix."""
    assert split_model("ollama/qwen3:8b") == ("ollama", "qwen3:8b")
    assert split_model("openrouter/anthropic/claude-sonnet-4.5") == (
        "openrouter",
        "anthropic/claude-sonnet-4.5",
    )


@pytest.mark.parametrize("bad", ["qwen3:8b", "/model", "ollama/", ""])
def test_split_model_rejects_references_without_a_provider(bad: str) -> None:
    with pytest.raises(ProviderError):
        split_model(bad)


def test_locality_of_a_reference() -> None:
    assert is_local_model("ollama/qwen3:8b")
    assert is_local_model("lmstudio/whatever")
    assert not is_local_model("openai/gpt-4o-mini")
    assert not is_local_model("nonsense")


def test_building_a_remote_provider_without_a_key_fails_clearly() -> None:
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        build_provider("openai", environ={})


def test_building_an_unknown_provider_lists_the_known_ones() -> None:
    with pytest.raises(ProviderError, match="Known:"):
        build_provider("not-a-provider", environ={})


def test_every_backend_declares_a_base_url() -> None:
    for name, (base_url, _) in BACKENDS.items():
        assert base_url.startswith("http"), name


# --------------------------------------------------------------------------- #
# OpenAI-compatible provider
# --------------------------------------------------------------------------- #


def test_openai_compat_chat() -> None:
    provider = OpenAICompatProvider("openai", api_key="k", client=_always(OPENAI_REPLY))
    completion = provider.chat("gpt-4o-mini", [Message(role="user", content="hi")])
    assert completion.text == "hello"
    assert completion.usage.input_tokens == 10


def test_openai_compat_sends_the_key_and_the_right_url() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=OPENAI_REPLY)

    provider = OpenAICompatProvider("groq", api_key="secret", client=_transport(handler))
    provider.chat("llama-3.3-70b", [Message(role="user", content="hi")])
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"


def test_openai_compat_parses_tool_calls_with_stringified_arguments() -> None:
    provider = OpenAICompatProvider("openai", api_key="k", client=_always(OPENAI_TOOL_REPLY))
    completion = provider.chat("gpt-4o-mini", [Message(role="user", content="hi")])
    assert completion.tool_calls[0].name == "respond"
    assert completion.tool_calls[0].arguments == {"question": "why", "effort": 2}


def test_openai_compat_surfaces_http_errors() -> None:
    provider = OpenAICompatProvider(
        "openai", api_key="k", client=_transport(lambda _: httpx.Response(401, text="nope"))
    )
    with pytest.raises(ProviderError, match="401"):
        provider.chat("gpt-4o-mini", [Message(role="user", content="hi")])


def test_openai_compat_prices_usage_when_costs_are_declared() -> None:
    provider = OpenAICompatProvider("openai", api_key="k", client=_always(OPENAI_REPLY))
    provider.declare(
        "gpt-4o-mini",
        Capabilities(context_window=128_000, cost_in_per_mtok=0.15, cost_out_per_mtok=0.60),
    )
    completion = provider.chat("gpt-4o-mini", [Message(role="user", content="hi")])
    assert completion.usage.cost_usd == pytest.approx((10 * 0.15 + 5 * 0.60) / 1e6)


def test_local_costs_stay_none() -> None:
    assert Usage(10, 5).priced(Capabilities(context_window=4096)).cost_usd is None


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #


def test_ollama_reads_capabilities_rather_than_assuming() -> None:
    provider = OllamaProvider(client=_always(OLLAMA_SHOW_TOOLS))
    capabilities = provider.capabilities("qwen3:8b")
    assert capabilities.tool_calling
    assert capabilities.context_window == 40960


def test_ollama_reports_a_model_without_tool_calling_honestly() -> None:
    provider = OllamaProvider(client=_always(OLLAMA_SHOW_NO_TOOLS))
    assert not provider.capabilities("llama3.2:3b").tool_calling


def test_ollama_caches_show() -> None:
    calls = {"n": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=OLLAMA_SHOW_TOOLS)

    provider = OllamaProvider(client=_transport(handler))
    provider.capabilities("qwen3:8b")
    provider.capabilities("qwen3:8b")
    assert calls["n"] == 1


def test_ollama_list_models() -> None:
    provider = OllamaProvider(client=_always(OLLAMA_TAGS))
    assert provider.list_models() == ["mistral:latest", "qwen3:8b"]


def test_ollama_says_what_to_do_when_the_server_is_down() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    provider = OllamaProvider(client=_transport(handler))
    with pytest.raises(ProviderError, match="ollama serve"):
        provider.list_models()


def test_ollama_chat_maps_its_own_token_counts() -> None:
    body = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "hi"},
        "prompt_eval_count": 7,
        "eval_count": 3,
        "done_reason": "stop",
    }
    provider = OllamaProvider(client=_always(body))
    completion = provider.chat("qwen3:8b", [Message(role="user", content="hi")])
    assert (completion.usage.input_tokens, completion.usage.output_tokens) == (7, 3)


def _recording_ollama(show: dict[str, Any]) -> tuple[OllamaProvider, list[dict[str, Any]]]:
    """An Ollama stub that answers /api/show and keeps every chat payload."""
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json=show)
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": "ok"}}
        )

    return OllamaProvider(client=_transport(handler)), sent


def test_ollama_states_the_context_it_needs() -> None:
    """Left unsaid, Ollama assumes 2048 and truncates the front of the prompt.

    That silently discards the system prompt and the dataset card — the model
    answers from the tail of the question and nothing in the reply says so.
    """
    provider, sent = _recording_ollama(OLLAMA_SHOW_TOOLS)
    provider.chat("qwen3:8b", [Message(role="user", content="hi")])
    # FIXES R2: 8192 rather than 2048, the session's fixed size.
    assert sent[0]["options"]["num_ctx"] == 8192


def test_ollama_grows_the_context_to_fit_a_long_prompt() -> None:
    provider, sent = _recording_ollama(OLLAMA_SHOW_TOOLS)
    provider.chat("qwen3:8b", [Message(role="user", content="x" * 30_000)])
    assert sent[0]["options"]["num_ctx"] == 16_384


def test_ollama_never_asks_for_more_context_than_the_model_has() -> None:
    """llama here declares 8192; asking for 32k would fail or thrash, not help."""
    provider, sent = _recording_ollama(OLLAMA_SHOW_NO_TOOLS)
    provider.chat("llama3:8b", [Message(role="user", content="x" * 200_000)])
    assert sent[0]["options"]["num_ctx"] == 8192


def test_a_caller_can_size_the_context_itself() -> None:
    provider, sent = _recording_ollama(OLLAMA_SHOW_TOOLS)
    provider.chat("qwen3:8b", [Message(role="user", content="hi")], num_ctx=4096)
    assert sent[0]["options"]["num_ctx"] == 4096


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #


def test_config_defaults_without_a_file(tmp_path: Path) -> None:
    config = load_config(tmp_path / "absent.toml", environ={})
    assert config.roles["planner"].startswith("ollama/")
    assert not config.budget.local_only
    assert config.path is None


def test_config_reads_roles_and_budget(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[roles]\nplanner = "openai/gpt-4o-mini"\n\n'
        "[budget]\nmax_usd_per_session = 1.25\nlocal_only = false\n",
        encoding="utf-8",
    )
    config = load_config(path, environ={})
    assert config.roles["planner"] == "openai/gpt-4o-mini"
    assert config.budget.max_usd_per_session == 1.25


def test_local_only_hard_fails_on_a_remote_role(tmp_path: Path) -> None:
    """A privacy switch that merely warned would not be a privacy switch."""
    path = tmp_path / "config.toml"
    path.write_text(
        '[roles]\nplanner = "openai/gpt-4o-mini"\n\n[budget]\nlocal_only = true\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="planner"):
        load_config(path, environ={})


def test_local_only_accepts_local_roles(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[roles]\nplanner = "ollama/qwen3:8b"\n\n[budget]\nlocal_only = true\n',
        encoding="utf-8",
    )
    assert load_config(path, environ={}).budget.local_only


def test_local_only_can_be_forced_from_the_environment(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[roles]\nplanner = "openai/gpt-4o-mini"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path, environ={"INSIGHTSMITH_LOCAL_ONLY": "1"})


def test_malformed_config_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("this is not = = toml", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not read"):
        load_config(path, environ={})


def test_non_string_role_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[roles]\nplanner = 42\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a string"):
        load_config(path, environ={})


# --------------------------------------------------------------------------- #
# JSON salvage
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Sure! Here is the answer:\n{"a": 1}\nHope that helps.',
        '  \n {"a": 1}  ',
    ],
)
def test_extract_json_salvages_what_small_models_actually_return(text: str) -> None:
    assert extract_json(text) == {"a": 1}


@pytest.mark.parametrize("text", ["no json here", "", "[1, 2, 3]", "{not json}"])
def test_extract_json_gives_up_honestly(text: str) -> None:
    assert extract_json(text) is None


# --------------------------------------------------------------------------- #
# router
# --------------------------------------------------------------------------- #


def _router(tmp_path: Path, roles: str, provider: Any) -> Router:
    path = tmp_path / "config.toml"
    path.write_text(roles, encoding="utf-8")
    router = Router(config=load_config(path, environ={}))
    router._providers["ollama"] = provider
    router._providers["openai"] = provider
    return router


def test_router_picks_tool_calling_when_available(tmp_path: Path) -> None:
    router = _router(
        tmp_path,
        '[roles]\nplanner = "ollama/qwen3:8b"\n',
        OllamaProvider(client=_always(OLLAMA_SHOW_TOOLS)),
    )
    assert router.route("planner").strategy is Strategy.TOOL_CALLING


def test_router_degrades_when_the_model_cannot_call_tools(tmp_path: Path) -> None:
    """The path that makes small local models usable at all."""
    router = _router(
        tmp_path,
        '[roles]\nplanner = "ollama/llama3.2:3b"\n',
        OllamaProvider(client=_always(OLLAMA_SHOW_NO_TOOLS)),
    )
    assert router.route("planner").strategy is Strategy.JSON_MODE


def test_router_refuses_a_remote_model_under_local_only(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[roles]\nplanner = "ollama/qwen3:8b"\n', encoding="utf-8")
    config = load_config(path, environ={})
    config.budget.local_only = True
    config.roles["planner"] = "openai/gpt-4o-mini"
    router = Router(config=config)
    with pytest.raises(ProviderError, match="local_only"):
        router.route("planner")


def test_router_reports_an_unconfigured_role(tmp_path: Path) -> None:
    router = _router(
        tmp_path,
        '[roles]\nplanner = "ollama/qwen3:8b"\n',
        OllamaProvider(client=_always(OLLAMA_SHOW_TOOLS)),
    )
    with pytest.raises(ProviderError, match="no model configured"):
        router.route("vision")


def test_structured_uses_the_tool_call_arguments(tmp_path: Path) -> None:
    replies = [OLLAMA_SHOW_TOOLS, OPENAI_TOOL_REPLY]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=replies[0] if "show" in str(request.url) else replies[1])

    provider = OpenAICompatProvider("openai", api_key="k", client=_transport(handler))
    path = tmp_path / "config.toml"
    path.write_text('[roles]\nplanner = "openai/gpt-4o-mini"\n', encoding="utf-8")
    router = Router(config=load_config(path, environ={}))
    router._providers["openai"] = provider

    result = router.structured(
        "planner", [Message(role="user", content="go")], schema={"type": "object"}
    )
    assert result == {"question": "why", "effort": 2}


def test_structured_retries_until_the_json_parses(tmp_path: Path) -> None:
    """Feed the failure back rather than giving up on the first bad reply."""
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=OLLAMA_SHOW_NO_TOOLS)
        attempts["n"] += 1
        text = "sorry, I cannot" if attempts["n"] == 1 else '{"ok": true}'
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": text}}
        )

    router = _router(
        tmp_path,
        '[roles]\nplanner = "ollama/llama3.2:3b"\n',
        OllamaProvider(client=_transport(handler)),
    )
    assert router.structured("planner", [Message(role="user", content="go")]) == {"ok": True}
    assert attempts["n"] == 2


def test_structured_gives_up_after_the_retry_budget(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=OLLAMA_SHOW_NO_TOOLS)
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": "nope"}}
        )

    router = _router(
        tmp_path,
        '[roles]\nplanner = "ollama/llama3.2:3b"\n',
        OllamaProvider(client=_transport(handler)),
    )
    with pytest.raises(ProviderError, match="did not return valid JSON"):
        router.structured("planner", [Message(role="user", content="go")], retries=2)


def test_budget_is_enforced(tmp_path: Path) -> None:
    provider = OpenAICompatProvider("openai", api_key="k", client=_always(OPENAI_REPLY))
    provider.declare(
        "gpt-4o-mini",
        Capabilities(context_window=8192, cost_in_per_mtok=1000.0, cost_out_per_mtok=1000.0),
    )
    path = tmp_path / "config.toml"
    path.write_text(
        '[roles]\nplanner = "openai/gpt-4o-mini"\n\n[budget]\nmax_usd_per_session = 0.001\n',
        encoding="utf-8",
    )
    router = Router(config=load_config(path, environ={}))
    router._providers["openai"] = provider

    with pytest.raises(BudgetError, match="budget"):
        for _ in range(10):
            router.complete("planner", [Message(role="user", content="hi")])


def test_message_wire_shape_round_trips_tool_calls() -> None:
    message = Message(role="assistant", content="", tool_calls=[])
    assert message.as_wire() == {"role": "assistant", "content": ""}
    tool_result = Message(role="tool", content="42", tool_call_id="call_1")
    assert tool_result.as_wire()["tool_call_id"] == "call_1"


def test_recorded_bodies_are_valid_json() -> None:
    """Guards the fixtures themselves against typos."""
    for body in (OPENAI_REPLY, OPENAI_TOOL_REPLY, OLLAMA_SHOW_TOOLS, OLLAMA_TAGS):
        assert json.loads(json.dumps(body)) == body


# --------------------------------------------------------------------------- #
# reasoning models and timeouts
# --------------------------------------------------------------------------- #


def test_a_slow_model_is_not_reported_as_an_absent_server() -> None:
    """A read timeout once said "is `ollama serve` running?" — it was running."""

    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    provider = OllamaProvider(client=_transport(handler), timeout=12.0)
    with pytest.raises(ProviderError) as caught:
        provider.list_models()
    message = str(caught.value)
    assert "no reply within 12s" in message or "sent no reply within 12s" in message
    assert "ollama serve" not in message


def test_a_genuinely_absent_server_still_says_so() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    provider = OllamaProvider(client=_transport(handler))
    with pytest.raises(ProviderError, match="ollama serve"):
        provider.list_models()


def _capture_chat(show: dict[str, Any]) -> tuple[OllamaProvider, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=show)
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": "{}"}}
        )

    return OllamaProvider(client=_transport(handler)), seen


def test_thinking_is_disabled_when_json_is_wanted() -> None:
    """Chain-of-thought into a JSON slot is latency for no output.

    qwen3:8b exceeded a 300s timeout thinking, and returned the same object in
    0.8s with thinking off.
    """
    provider, seen = _capture_chat(OLLAMA_SHOW_THINKING)
    provider.chat("qwen3:8b", [Message(role="user", content="go")], json_mode=True)
    assert seen[0]["think"] is False
    assert seen[0]["format"] == "json"


def test_thinking_is_disabled_when_tools_are_used() -> None:
    provider, seen = _capture_chat(OLLAMA_SHOW_THINKING)
    provider.chat("qwen3:8b", [Message(role="user", content="go")], tools=[{"type": "function"}])
    assert seen[0]["think"] is False


def test_thinking_is_left_alone_for_free_form_replies() -> None:
    """Only structured output pays for reasoning it cannot use."""
    provider, seen = _capture_chat(OLLAMA_SHOW_THINKING)
    provider.chat("qwen3:8b", [Message(role="user", content="explain")])
    assert "think" not in seen[0]


def test_a_model_without_reasoning_is_sent_no_think_flag() -> None:
    provider, seen = _capture_chat(OLLAMA_SHOW_NO_TOOLS)
    provider.chat("llama3.2:3b", [Message(role="user", content="go")], json_mode=True)
    assert "think" not in seen[0]


def test_the_caller_can_force_thinking_back_on() -> None:
    provider, seen = _capture_chat(OLLAMA_SHOW_THINKING)
    provider.chat("qwen3:8b", [Message(role="user", content="go")], json_mode=True, think=True)
    assert seen[0]["think"] is True


def test_thinks_reads_the_capability_list() -> None:
    assert OllamaProvider(client=_always(OLLAMA_SHOW_THINKING)).thinks("qwen3:8b")
    assert not OllamaProvider(client=_always(OLLAMA_SHOW_NO_TOOLS)).thinks("llama3.2:3b")


def test_ensure_config_writes_something_worth_reading(tmp_path: Path) -> None:
    """The file exists to be edited, so a bare dump of defaults would waste it."""
    target = tmp_path / "deep" / "config.toml"

    path, created = ensure_config(target)

    assert created and path == target
    text = target.read_text(encoding="utf-8")
    assert "[roles]" in text and "[budget]" in text
    assert "local_only" in text and "#" in text, "it should explain itself"
    # Writing it must not change how anything behaves: the values are defaults.
    written = load_config(target, environ={}).roles
    assert written == load_config(tmp_path / "absent.toml", environ={}).roles


def test_ensure_config_never_overwrites(tmp_path: Path) -> None:
    target = tmp_path / "config.toml"
    target.write_text('[roles]\ncoder = "ollama/mine"\n', encoding="utf-8")

    path, created = ensure_config(target)

    assert not created
    assert load_config(path, environ={}).roles["coder"] == "ollama/mine"


def test_ensure_config_can_be_told_which_models_to_write(tmp_path: Path) -> None:
    ensure_config(tmp_path / "config.toml", roles={"coder": "ollama/tiny:1b"})

    assert load_config(tmp_path / "config.toml", environ={}).roles["coder"] == "ollama/tiny:1b"


def test_reading_and_writing_agree_on_where_the_file_is(tmp_path: Path) -> None:
    """They resolve the path separately, so they must resolve it the same way."""
    target = tmp_path / "elsewhere.toml"
    environ = {"INSIGHTSMITH_CONFIG": str(target)}

    assert config_path(environ=environ) == target
    assert ensure_config(environ=environ)[0] == target
    assert load_config(environ=environ).path == target


def test_a_path_that_cannot_be_written_is_a_config_error(tmp_path: Path) -> None:
    """A read-only home is worth saying plainly, not worth a traceback."""
    blocked = tmp_path / "in-the-way"
    blocked.write_text("not a directory", encoding="utf-8")

    with pytest.raises(ConfigError, match="could not create"):
        ensure_config(blocked / "config.toml")


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("0.0.0.0", "http://0.0.0.0:11434"),  # noqa: S104 - a client address, not a bind
        ("localhost", "http://localhost:11434"),
        ("https://h:443/", "https://h:443"),
    ],
)
def test_ollama_host_is_read_the_way_ollama_reads_it(given: str, expected: str) -> None:
    """# FIXES B6: Ollama accepts a host without a scheme or port; httpx does not."""
    from_env = build_provider("ollama", environ={"OLLAMA_HOST": given})
    from_config = build_provider("ollama", base_urls={"ollama": given}, environ={})

    assert isinstance(from_env, OllamaProvider) and isinstance(from_config, OllamaProvider)
    assert from_env.host == expected
    assert from_config.host == expected


def test_local_only_at_the_top_level_is_honoured(tmp_path: Path) -> None:
    """# FIXES P1: the README put it there, and a privacy switch must not be ignored."""
    path = tmp_path / "config.toml"
    path.write_text('local_only = true\n\n[roles]\ncoder = "openai/gpt-4o"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="local_only"):
        load_config(path, environ={})


def test_local_only_checks_the_address_not_the_provider_name(tmp_path: Path) -> None:
    """# FIXES P2: a "local" backend pointed at another host sends the data there."""
    path = tmp_path / "config.toml"
    path.write_text(
        '[roles]\ncoder = "vllm/qwen3"\n\n[budget]\nlocal_only = true\n\n'
        '[base_urls]\nvllm = "https://inference.example.com/v1"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as caught:
        load_config(path, environ={})

    assert "coder" in str(caught.value)
    assert "https://inference.example.com/v1" in str(caught.value)


@pytest.mark.parametrize(
    ("roles", "base_urls", "environ"),
    [
        ('coder = "vllm/qwen3"', 'vllm = "http://127.0.0.1:8000/v1"', {}),
        ('coder = "ollama/qwen3:8b"', 'ollama = "http://localhost:11434"', {}),
        ('coder = "ollama/qwen3:8b"', "", {"OLLAMA_HOST": "0.0.0.0"}),  # noqa: S104 - client side
        ('coder = "ollama/qwen3:8b"', "", {"OLLAMA_HOST": "[::1]:11434"}),
    ],
)
def test_local_only_accepts_this_machine_by_any_of_its_names(
    tmp_path: Path, roles: str, base_urls: str, environ: dict[str, str]
) -> None:
    """# FIXES P2: loopback, localhost and the unspecified address are this machine."""
    path = tmp_path / "config.toml"
    path.write_text(
        f"[roles]\n{roles}\n\n[budget]\nlocal_only = true\n\n[base_urls]\n{base_urls}\n",
        encoding="utf-8",
    )
    assert load_config(path, environ=environ).budget.local_only


def test_local_only_refuses_ollama_on_another_host(tmp_path: Path) -> None:
    """# FIXES P2: no DNS lookup; any name other than this machine's is remote."""
    path = tmp_path / "config.toml"
    path.write_text("[budget]\nlocal_only = true\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="gpu-box"):
        load_config(path, environ={"OLLAMA_HOST": "gpu-box:11434"})


def test_the_router_checks_the_address_too(tmp_path: Path, monkeypatch) -> None:
    """# FIXES P2: the router's own local_only check resolves the address as well."""
    path = tmp_path / "config.toml"
    path.write_text('[roles]\nplanner = "ollama/qwen3:8b"\n', encoding="utf-8")
    config = load_config(path, environ={})
    config.budget.local_only = True
    monkeypatch.setenv("OLLAMA_HOST", "gpu-box:11434")

    with pytest.raises(ProviderError, match="gpu-box"):
        Router(config=config).route("planner")


def test_an_unknown_role_is_an_error_that_lists_the_real_ones(tmp_path: Path) -> None:
    """# FIXES B7: a misspelt role loaded and was never used."""
    path = tmp_path / "config.toml"
    path.write_text('[roles]\ncodr = "ollama/tiny:1b"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="codr") as caught:
        load_config(path, environ={})
    assert "planner" in str(caught.value) and "coder" in str(caught.value)


def test_uncommenting_the_template_s_engine_line_takes_effect(tmp_path: Path) -> None:
    """# FIXES B7: the commented `engine` line sat inside [budget], where it was ignored."""
    target = tmp_path / "config.toml"
    ensure_config(target)
    text = target.read_text(encoding="utf-8")
    assert text.index("engine =") < text.index("\n[roles]\n")

    target.write_text(text.replace('# engine = "polars"', 'engine = "pandas"'), encoding="utf-8")

    assert load_config(target, environ={}).engine.value == "pandas"


def _chat_answering(*statuses: int) -> tuple[OllamaProvider, list[int]]:
    """A provider whose chat endpoint answers with these statuses, in order."""
    sent: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=OLLAMA_SHOW_NO_TOOLS)
        status = statuses[min(len(sent), len(statuses) - 1)]
        sent.append(status)
        if status != 200:
            return httpx.Response(status, text="tool call parse error")
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": "ok"}}
        )

    return OllamaProvider(client=_transport(handler)), sent


def test_one_server_error_is_retried(monkeypatch) -> None:
    """# FIXES B12: a single HTTP 500 from Ollama ended a whole run."""
    monkeypatch.setattr("insightsmith.llm.ollama._RETRY_DELAY", 0.0)
    provider, sent = _chat_answering(500, 200)

    completion = provider.chat("llama3.2:3b", [Message(role="user", content="go")])

    assert completion.text == "ok"
    assert sent == [500, 200]


def test_a_second_server_error_is_not_retried_again(monkeypatch) -> None:
    """# FIXES B12"""
    monkeypatch.setattr("insightsmith.llm.ollama._RETRY_DELAY", 0.0)
    provider, sent = _chat_answering(500, 500, 200)

    with pytest.raises(ProviderError, match="500"):
        provider.chat("llama3.2:3b", [Message(role="user", content="go")])
    assert sent == [500, 500]


def test_a_client_error_is_never_retried(monkeypatch) -> None:
    """# FIXES B12: a 4xx is the request's fault and fails the same way twice."""
    monkeypatch.setattr("insightsmith.llm.ollama._RETRY_DELAY", 0.0)
    provider, sent = _chat_answering(404, 200)

    with pytest.raises(ProviderError, match="404"):
        provider.chat("llama3.2:3b", [Message(role="user", content="go")])
    assert sent == [404]


def test_a_timeout_is_never_retried(monkeypatch) -> None:
    """# FIXES B12: a timeout has already spent minutes; a second wait doubles them."""
    monkeypatch.setattr("insightsmith.llm.ollama._RETRY_DELAY", 0.0)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=OLLAMA_SHOW_NO_TOOLS)
        calls.append("chat")
        raise httpx.ReadTimeout("slow", request=request)

    provider = OllamaProvider(client=_transport(handler))
    with pytest.raises(ProviderError, match="no reply"):
        provider.chat("llama3.2:3b", [Message(role="user", content="go")])
    assert calls == ["chat"]


class _ProseUntilJsonMode:
    """A tool-calling model that ignores the tool, and answers in JSON only when
    asked in JSON mode, the way qwen3.6 did."""

    def __init__(self) -> None:
        self.requests: list[tuple[list[Message], dict[str, Any]]] = []

    def capabilities(self, model: str) -> Capabilities:
        return Capabilities(context_window=8192, tool_calling=True, json_mode=True)

    def chat(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        **options: Any,
    ) -> Completion:
        self.requests.append((list(messages), {"tools": tools, **options}))
        if options.get("json_mode"):
            return Completion(text='{"question": "why", "effort": 2}', model=model)
        return Completion(text="Let me think about which question matters most here.", model=model)


def test_a_tool_call_that_never_comes_is_re_asked_in_json_mode_with_the_schema(
    tmp_path: Path,
) -> None:
    """# FIXES R1: the fallback re-sent the same messages without the tool, the schema
    or JSON mode, so the model answered in prose again."""
    provider = _ProseUntilJsonMode()
    router = _router(tmp_path, '[roles]\nplanner = "ollama/qwen3:8b"\n', provider)
    schema = {"type": "object", "properties": {"question": {"type": "string"}}}

    result = router.structured("planner", [Message(role="user", content="go")], schema=schema)

    assert result == {"question": "why", "effort": 2}
    fallback_messages, fallback_options = provider.requests[1]
    assert fallback_options.get("json_mode") is True
    assert fallback_options.get("tools") is None
    assert fallback_messages[0].role == "system"
    assert json.dumps(schema, indent=2) in fallback_messages[0].content


def test_requests_of_different_sizes_keep_one_context() -> None:
    """# FIXES R2: every change of num_ctx reloads the model, and reloads took
    26-74 % of all model time."""
    provider, sent = _recording_ollama(OLLAMA_SHOW_TOOLS)
    provider.chat("qwen3:8b", [Message(role="user", content="hi")])
    provider.chat("qwen3:8b", [Message(role="user", content="x" * 12_000)])

    assert [request["options"]["num_ctx"] for request in sent] == [8192, 8192]


def test_a_request_larger_than_the_fixed_context_still_gets_room() -> None:
    """# FIXES R2"""
    provider, sent = _recording_ollama(OLLAMA_SHOW_TOOLS)
    provider.chat("qwen3:8b", [Message(role="user", content="x" * 30_000)])

    assert sent[0]["options"]["num_ctx"] == 16_384


def test_the_configured_context_is_used_and_capped_at_the_window(tmp_path: Path) -> None:
    """# FIXES R2: [ollama] num_ctx sets the size, and no model is asked for more
    than it has."""
    path = tmp_path / "config.toml"
    path.write_text('[roles]\nplanner = "ollama/qwen3:8b"\n\n[ollama]\nnum_ctx = 4096\n')
    config = load_config(path, environ={})
    assert config.ollama.num_ctx == 4096
    assert Router(config=config).provider_for("ollama").num_ctx == 4096  # type: ignore[attr-defined]

    small, sent = _recording_ollama(OLLAMA_SHOW_TOOLS)
    small.num_ctx = 4096
    small.chat("qwen3:8b", [Message(role="user", content="hi")])
    large, sent_large = _recording_ollama(OLLAMA_SHOW_NO_TOOLS)
    large.num_ctx = 65_536
    large.chat("llama3:8b", [Message(role="user", content="hi")])

    assert sent[0]["options"]["num_ctx"] == 4096
    assert sent_large[0]["options"]["num_ctx"] == 8192  # llama's window


def test_the_ollama_table_is_a_known_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """# FIXES R2: B7 warns about unknown top-level keys, and [ollama] is now a real one."""
    path = tmp_path / "config.toml"
    path.write_text("[ollama]\nnum_ctx = 8192\n")
    load_config(path, environ={})

    assert "unknown" not in capsys.readouterr().err


def test_the_warm_up_loads_the_model_under_a_longer_timeout() -> None:
    # FIXES Q11
    """A cold load inside the chat's own timeout failed the first question."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"model": "qwen3:8b", "response": "", "done": True})

    provider = OllamaProvider(client=_transport(handler), timeout=120.0, num_ctx=4096)
    provider.warm_up("qwen3:8b")

    assert len(seen) == 1
    assert seen[0].url.path == "/api/generate"
    body = json.loads(seen[0].content)
    assert body["model"] == "qwen3:8b" and body["prompt"] == ""
    assert body["options"]["num_ctx"] == 4096, "a different context would reload the model"
    assert seen[0].extensions["timeout"]["read"] > 120.0


def test_the_ollama_timeout_comes_from_the_config(tmp_path: Path) -> None:
    # FIXES Q11
    path = tmp_path / "config.toml"
    path.write_text('[roles]\nplanner = "ollama/qwen3:8b"\n\n[ollama]\ntimeout = 600\n')

    config = load_config(path, environ={})

    assert config.ollama.timeout == 600
    assert Router(config=config).provider_for("ollama").timeout == 600  # type: ignore[attr-defined]
    assert load_config(tmp_path / "absent.toml", environ={}).ollama.timeout == 300


@pytest.mark.parametrize("value", ["0", "-5", '"slow"', "true"])
def test_a_timeout_that_is_not_a_positive_number_is_refused(tmp_path: Path, value: str) -> None:
    # FIXES Q11
    path = tmp_path / "config.toml"
    path.write_text(f"[ollama]\ntimeout = {value}\n")

    with pytest.raises(ConfigError, match="timeout"):
        load_config(path, environ={})


# --------------------------------------------------------------------------- #
# 1.0.0: the config keys are frozen
# --------------------------------------------------------------------------- #

#: Every key 1.0.0 reads, set to something other than its default.
EVERY_KEY = """\
engine = "pandas"
local_only = false

[roles]
planner = "ollama/qwen3:8b"
coder = "ollama/qwen3:8b"
critic = "ollama/qwen3:8b"
cheap = "ollama/qwen3.5:2b"
vision = "ollama/qwen3:8b"
reasoner = "ollama/qwen3:8b"
embed = "ollama/qwen3:8b"

[budget]
max_usd_per_session = 1.25
local_only = true

[base_urls]
lmstudio = "http://localhost:1234/v1"

[ollama]
num_ctx = 4096
timeout = 120

[sandbox]
isolation = "required"
"""


def test_a_file_with_every_known_key_loads(tmp_path: Path) -> None:
    # FIXES X4
    path = tmp_path / "config.toml"
    path.write_text(EVERY_KEY, encoding="utf-8")

    config = load_config(path, environ={})

    assert config.engine.value == "pandas"
    assert config.roles["cheap"] == "ollama/qwen3.5:2b"
    assert config.budget.max_usd_per_session == 1.25 and config.budget.local_only
    assert config.base_urls == {"lmstudio": "http://localhost:1234/v1"}
    assert (config.ollama.num_ctx, config.ollama.timeout) == (4096, 120.0)
    assert config.sandbox.isolation.value == "required"


def test_every_role_on_one_small_local_model_with_local_only_loads(tmp_path: Path) -> None:
    # FIXES X4: the shape of a minimal private setup must keep loading.
    roles = "\n".join(f'{role} = "ollama/qwen3.5:2b"' for role in ROLES)
    path = tmp_path / "config.toml"
    path.write_text(f"local_only = true\n\n[roles]\n{roles}\n", encoding="utf-8")

    config = load_config(path, environ={})

    assert config.budget.local_only
    assert set(config.roles.values()) == {"ollama/qwen3.5:2b"}


@pytest.mark.parametrize(
    ("body", "named"),
    [
        ("colour = 1\n", "colour"),
        ("[budget]\nmax_usd = 1.0\n", "budget.max_usd"),
        ("[ollama]\nnum_context = 4096\n", "ollama.num_context"),
        ("[sandbox]\nisolate = true\n", "sandbox.isolate"),
    ],
)
def test_an_unknown_key_is_an_error_that_names_it(tmp_path: Path, body: str, named: str) -> None:
    # FIXES X4
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")

    with pytest.raises(ConfigError) as caught:
        load_config(path, environ={})

    assert repr(named) in str(caught.value)
    assert "are:" in str(caught.value), "the message lists the keys that exist"


@pytest.mark.parametrize(("alias", "role"), [("ideation", "planner"), ("narrator", "cheap")])
def test_the_old_role_names_are_refused_with_their_new_names(
    tmp_path: Path, alias: str, role: str
) -> None:
    # FIXES X4: 0.9 read these with a warning.
    path = tmp_path / "config.toml"
    path.write_text(f'[roles]\n{alias} = "ollama/tiny:1b"\n', encoding="utf-8")

    with pytest.raises(ConfigError) as caught:
        load_config(path, environ={})

    assert f"roles.{alias}" in str(caught.value) and f"roles.{role}" in str(caught.value)


def test_engine_under_budget_is_refused_with_where_it_belongs(tmp_path: Path) -> None:
    # FIXES X4: 0.9 used it with a warning.
    path = tmp_path / "config.toml"
    path.write_text('[budget]\nengine = "pandas"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="top level"):
        load_config(path, environ={})


@pytest.mark.parametrize("table", ["roles", "budget", "ollama", "sandbox", "base_urls"])
def test_a_table_written_as_a_value_is_an_error(tmp_path: Path, table: str) -> None:
    # FIXES X4
    path = tmp_path / "config.toml"
    path.write_text(f"{table} = 5\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=f"\\[{table}\\]"):
        load_config(path, environ={})
