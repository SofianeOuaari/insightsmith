"""Ollama, written natively rather than through its OpenAI-compatible endpoint.

Local inference needs things the OpenAI shape cannot express: ``/api/show`` for
the architecture the KV-cache maths depends on, ``/api/ps`` for what is resident,
``/api/pull`` with progress, and ``keep_alive`` / ``num_ctx`` / ``num_gpu``
options. Those are the whole reason to run locally, so they get a real client.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from typing import Any, Final

import httpx

from insightsmith.config import DEFAULT_NUM_CTX, DEFAULT_OLLAMA_TIMEOUT
from insightsmith.errors import ProviderError
from insightsmith.llm.base import Capabilities, Chunk, Completion, Message, ToolCall, Usage

__all__ = ["DEFAULT_HOST", "OllamaProvider", "normalise_host"]

DEFAULT_HOST: Final = "http://localhost:11434"
_DEFAULT_PORT: Final = 11434
#: Generous by default: a cold 8B model partially offloaded to CPU is slow to
#: first token, and a premature timeout looks like a hang to the caller.
#: ``[ollama] timeout`` changes it.
DEFAULT_TIMEOUT: Final = DEFAULT_OLLAMA_TIMEOUT
#: Loading a model gets this many times the request timeout. A 2.7 GB model took
#: 320 s to load on a busy node, past the 300 s a question is allowed.
_WARM_UP_FACTOR: Final = 3
#: Seconds before the one retry of a chat that failed on the server's side. A
#: 5xx can be transient (gpt-oss once got a 500 from a tool-call parse error
#: inside Ollama, and it ended the run). A 4xx is the request's fault and fails
#: the same way again, and a timeout has already spent minutes, so neither is
#: retried.
_RETRY_DELAY: Final = 1.0
_DEFAULT_CONTEXT: Final = 4096
#: Ollama defaults ``num_ctx`` to 2048 and silently *truncates from the front* of
#: anything longer — which throws away the system prompt and the dataset card and
#: leaves the model answering from the tail of the question. Nothing in the reply
#: says this happened. So every request states the context it needs.
#:
#: Deliberately pessimistic: JSON and code tokenize nearer 3 characters per token
#: than English prose's 4, and over-asking costs a little KV cache where
#: under-asking costs the prompt.
_CHARS_PER_TOKEN: Final = 3.0
#: Room for the reply on top of the prompt.
_CONTEXT_HEADROOM: Final = 1024
#: Changing ``num_ctx`` makes Ollama reload the model, so round to powers of two:
#: a request settles onto one of a handful of sizes and stops thrashing.
_CONTEXT_FLOOR: Final = 2048


def normalise_host(value: str) -> str:
    """An Ollama address read the way Ollama itself reads ``OLLAMA_HOST``.

    Ollama accepts ``127.0.0.1:11434``, ``0.0.0.0`` and ``localhost``; httpx
    refuses all three for want of a scheme. Without a scheme the address gets
    ``http://`` and, if it has no port, Ollama's own. With a scheme it is left as
    written, since Ollama then defaults to the scheme's port, as httpx does.
    """
    text = value.strip().rstrip("/")
    if not text:
        return DEFAULT_HOST
    if "://" in text:
        return text
    hostport, slash, path = text.partition("/")
    if hostport.startswith("["):
        has_port = "]:" in hostport
    elif hostport.count(":") > 1:  # a bare IPv6 address
        hostport, has_port = f"[{hostport}]", False
    else:
        has_port = ":" in hostport
    if not has_port:
        hostport = f"{hostport}:{_DEFAULT_PORT}"
    return f"http://{hostport}{slash}{path}"


class OllamaProvider:
    """A local Ollama server."""

    name = "ollama"
    local = True

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        num_ctx: int = DEFAULT_NUM_CTX,
    ) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout
        #: The context every request gets unless it needs more (``[ollama] num_ctx``).
        self.num_ctx = num_ctx
        self._client = client
        self._shown: dict[str, dict[str, Any]] = {}

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        retry_server_error: bool = False,
        timeout: float | None = None,
    ) -> Any:
        response = self._send(method, path, payload, timeout=timeout)
        if retry_server_error and response.status_code >= 500:
            time.sleep(_RETRY_DELAY)
            response = self._send(method, path, payload, timeout=timeout)
        if response.status_code >= 400:
            raise ProviderError(f"ollama: HTTP {response.status_code}: {response.text[:200]}")
        return response.json()

    def _send(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
        *,
        timeout: float | None = None,
    ) -> httpx.Response:
        limit = self.timeout if timeout is None else timeout
        try:
            return self.client.request(method, f"{self.host}{path}", json=payload, timeout=limit)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderError(
                f"ollama: {self.host} is not reachable ({exc}). Is `ollama serve` running?"
            ) from exc
        except httpx.TimeoutException as exc:
            # The server answered the connection but not in time. Saying "not
            # reachable" here sends the user to check a service that is running.
            raise ProviderError(
                f"ollama: {self.host} accepted the connection but sent no reply within "
                f"{limit:g}s. The model is likely loading, partially offloaded to CPU, "
                "or reasoning at length. Try a smaller model, raise [ollama] timeout in "
                "the config, or see `ismith doctor` for what fits this machine."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"ollama: request to {path} failed: {exc}") from exc

    # -- native endpoints ------------------------------------------------ #

    def show(self, model: str) -> dict[str, Any]:
        """``/api/show`` — architecture and capabilities, cached per model."""
        if model not in self._shown:
            body = self._request("POST", "/api/show", {"model": model})
            self._shown[model] = body if isinstance(body, dict) else {}
        return self._shown[model]

    def warm_up(self, model: str) -> None:
        """Load ``model`` before the first question, under a longer timeout.

        A cold model loads inside the first chat's timeout otherwise, and on a
        busy machine that load alone can use it up. An empty prompt to
        ``/api/generate`` loads the model and generates nothing. It asks for the
        session's ``num_ctx``, because a different one would make the first chat
        load it again; no ``keep_alive`` is sent, as the chats send none either.
        """
        self._request(
            "POST",
            "/api/generate",
            {"model": model, "prompt": "", "stream": False, "options": {"num_ctx": self.num_ctx}},
            timeout=self.timeout * _WARM_UP_FACTOR,
        )

    def resident(self) -> list[str]:
        """``/api/ps`` — models currently loaded in memory."""
        body = self._request("GET", "/api/ps")
        return [str(m.get("name", "")) for m in (body or {}).get("models", [])]

    def pull(self, model: str) -> Iterator[str]:
        """``/api/pull``, yielding progress lines."""
        try:
            with self.client.stream(
                "POST", f"{self.host}/api/pull", json={"model": model}
            ) as response:
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        status = json.loads(line).get("status")
                    except ValueError:
                        continue
                    if status:
                        yield str(status)
        except httpx.HTTPError as exc:
            raise ProviderError(f"ollama: pull failed: {exc}") from exc

    # -- protocol -------------------------------------------------------- #

    def capabilities(self, model: str) -> Capabilities:
        """Read from ``/api/show`` rather than assumed.

        Ollama reports a ``capabilities`` array, so tool-calling support is a
        fact about the model rather than a guess — which is what lets the router
        pick the prompted-JSON path deliberately instead of failing at runtime.
        """
        body = self.show(model)
        info = body.get("model_info") or {}
        listed = {str(c).lower() for c in (body.get("capabilities") or [])}
        context = next(
            (int(v) for k, v in info.items() if k.endswith("context_length")), _DEFAULT_CONTEXT
        )
        return Capabilities(
            context_window=context,
            max_output=min(4096, context),
            tool_calling="tools" in listed,
            json_mode=True,  # Ollama honours format=json for every model
            vision="vision" in listed,
        )

    def context_for(self, model: str, messages: Sequence[Message], extra: int = 0) -> int:
        """The ``num_ctx`` this request needs, capped by what the model has.

        At least ``self.num_ctx``, so requests of different sizes ask for the
        same context and Ollama does not reload the model between them. A prompt
        that needs more gets the next power of two, never the model's maximum: a
        128k model asked a short question should not allocate a 128k KV cache.
        """
        chars = sum(len(message.content) for message in messages) + extra
        needed = int(chars / _CHARS_PER_TOKEN) + _CONTEXT_HEADROOM
        window = self.capabilities(model).context_window
        size = _CONTEXT_FLOOR
        while size < needed and size < window:
            size *= 2
        return min(max(size, self.num_ctx), window)

    def thinks(self, model: str) -> bool:
        """Whether the model emits a separate reasoning stream."""
        listed = {str(c).lower() for c in (self.show(model).get("capabilities") or [])}
        return "thinking" in listed

    def list_models(self) -> list[str]:
        body = self._request("GET", "/api/tags")
        return sorted(str(m.get("name", "")) for m in (body or {}).get("models", []))

    def size_gb(self, model: str) -> float | None:
        """``/api/tags`` — the size of the model file, or None if it is not listed."""
        body = self._request("GET", "/api/tags")
        wanted = {model, f"{model}:latest"}
        for entry in (body or {}).get("models", []) if isinstance(body, dict) else []:
            size = entry.get("size")
            if str(entry.get("name", "")) in wanted and isinstance(size, int | float) and size > 0:
                return float(size) / 1e9
        return None

    def chat(
        self,
        model: str,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        **options: Any,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [m.as_wire() for m in messages],
            "stream": False,
        }
        wants_json = bool(options.pop("json_mode", False))
        if tools:
            payload["tools"] = list(tools)
        if wants_json:
            payload["format"] = "json"

        # Reasoning models put their chain-of-thought in `thinking` and leave
        # `content` empty. When the answer must be a JSON object that is pure
        # latency for no output: qwen3:8b spent past a 300s timeout thinking,
        # and returned the same object in 0.8s with thinking off. Callers can
        # still force it either way with think=.
        think = options.pop("think", None)
        if think is None and (tools or wants_json) and self.thinks(model):
            think = False
        if think is not None:
            payload["think"] = bool(think)

        for passthrough in ("keep_alive",):
            if passthrough in options:
                payload[passthrough] = options.pop(passthrough)
        options.setdefault(
            "num_ctx",
            self.context_for(model, messages, extra=len(json.dumps(tools or []))),
        )
        payload["options"] = options

        body = self._request("POST", "/api/chat", payload, retry_server_error=True)
        message = (body or {}).get("message") or {}
        return Completion(
            text=str(message.get("content") or ""),
            model=str(body.get("model") or model),
            tool_calls=_parse_tool_calls(message.get("tool_calls")),
            usage=Usage(
                input_tokens=int(body.get("prompt_eval_count", 0)),
                output_tokens=int(body.get("eval_count", 0)),
            ),
            finish_reason=str(body.get("done_reason") or "stop"),
        )

    def stream(self, model: str, messages: Sequence[Message], **options: Any) -> Iterator[Chunk]:
        options.setdefault("num_ctx", self.context_for(model, messages))
        payload = {
            "model": model,
            "messages": [m.as_wire() for m in messages],
            "stream": True,
        }
        if options:
            payload["options"] = options
        try:
            with self.client.stream("POST", f"{self.host}/api/chat", json=payload) as response:
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        body = json.loads(line)
                    except ValueError:
                        continue
                    yield Chunk(
                        text=str((body.get("message") or {}).get("content") or ""),
                        done=bool(body.get("done")),
                    )
        except httpx.HTTPError as exc:
            raise ProviderError(f"ollama: stream failed: {exc}") from exc


def _parse_tool_calls(raw: Any) -> list[ToolCall]:
    if not isinstance(raw, list):
        return []
    calls: list[ToolCall] = []
    for index, item in enumerate(raw):
        function = item.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {"_raw": arguments}
        calls.append(
            ToolCall(
                id=str(item.get("id") or f"call_{index}"),
                name=str(function.get("name", "")),
                arguments=arguments if isinstance(arguments, dict) else {},
            )
        )
    return calls
