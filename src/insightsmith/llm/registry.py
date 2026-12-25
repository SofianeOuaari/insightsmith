"""Model strings and provider construction.

Model strings are ``provider/model``. The split is on the *first* slash only, so
``openrouter/anthropic/claude-sonnet-4.5`` keeps its vendor prefix intact as part
of the model name.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from typing import Any, Final
from urllib.parse import urlsplit

from insightsmith.errors import ProviderError
from insightsmith.llm.base import Provider
from insightsmith.llm.ollama import DEFAULT_HOST, OllamaProvider, normalise_host
from insightsmith.llm.openai_compat import BACKENDS, LOCAL_BACKENDS, OpenAICompatProvider

__all__ = [
    "build_provider",
    "is_local_model",
    "known_providers",
    "resolve_base_url",
    "split_model",
]

#: Providers that never send data off the machine.
LOCAL_PROVIDERS: Final = frozenset({"ollama"}) | LOCAL_BACKENDS


def split_model(reference: str) -> tuple[str, str]:
    """``"ollama/qwen3:8b"`` -> ``("ollama", "qwen3:8b")``.

    Raises:
        ProviderError: if the reference has no provider prefix.
    """
    provider, separator, model = reference.partition("/")
    if not separator or not provider or not model:
        raise ProviderError(
            f"{reference!r} is not a provider/model reference, e.g. 'ollama/qwen3:8b'"
        )
    return provider, model


def is_local_model(
    reference: str,
    *,
    base_urls: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Whether a model reference stays on this machine.

    That takes two things: a provider that runs the model itself, and an address
    on this machine. A local backend pointed at another host sends the card
    there, so the provider's name alone proves nothing. The address is the one
    :func:`build_provider` would use, and no DNS lookup is made: any host name
    other than ``localhost`` counts as remote.
    """
    try:
        provider, _ = split_model(reference)
    except ProviderError:
        return False
    if provider not in LOCAL_PROVIDERS:
        return False
    return _is_this_machine(resolve_base_url(provider, base_urls=base_urls, environ=environ))


def resolve_base_url(
    name: str,
    *,
    base_urls: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """The address a provider would be sent to: ``base_urls``, then the default.

    For Ollama, ``OLLAMA_HOST`` comes between the two, as it does for Ollama.
    Empty for an unknown provider with no configured address.
    """
    env = os.environ if environ is None else environ
    overrides = base_urls or {}
    if name == "ollama":
        return normalise_host(overrides.get("ollama", env.get("OLLAMA_HOST", DEFAULT_HOST)))
    known = BACKENDS.get(name)
    return overrides.get(name) or (known[0] if known else "")


def _is_this_machine(url: str) -> bool:
    """Loopback, ``localhost``, the unspecified address or a unix socket.

    ``0.0.0.0`` and ``::`` are what a server binds to; on the client side they
    reach this machine, which is how Ollama users commonly set ``OLLAMA_HOST``.
    """
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".")
    except ValueError:
        return False
    if parts.scheme in {"unix", "http+unix", "https+unix"}:
        return True
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback or address.is_unspecified


def known_providers() -> list[str]:
    return sorted({"ollama", *BACKENDS})


def build_provider(
    name: str,
    *,
    base_urls: dict[str, str] | None = None,
    environ: dict[str, str] | None = None,
    num_ctx: int | None = None,
    timeout: float | None = None,
) -> Provider:
    """Construct a provider by name.

    ``num_ctx`` and ``timeout`` are Ollama's ``[ollama] num_ctx`` and ``timeout``.

    Raises:
        ProviderError: for an unknown provider, or a remote one with no API key.
    """
    env = os.environ if environ is None else environ
    overrides = base_urls or {}

    if name == "ollama":
        host = resolve_base_url(name, base_urls=overrides, environ=env)
        settings: dict[str, Any] = {}
        if num_ctx is not None:
            settings["num_ctx"] = num_ctx
        if timeout is not None:
            settings["timeout"] = timeout
        return OllamaProvider(host=host, **settings)

    known = BACKENDS.get(name)
    if known is None and name not in overrides:
        raise ProviderError(f"unknown provider {name!r}. Known: {', '.join(known_providers())}")

    base_url = resolve_base_url(name, base_urls=overrides, environ=env)
    key_variable = known[1] if known else ""
    api_key = env.get(key_variable) if key_variable else None
    if key_variable and not api_key and name not in LOCAL_BACKENDS:
        raise ProviderError(f"{name} needs an API key: set {key_variable}")

    return OpenAICompatProvider(name, base_url=base_url, api_key=api_key)
