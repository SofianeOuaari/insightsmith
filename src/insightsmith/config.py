"""Configuration from ``~/.insightsmith/config.toml`` and the environment.

The one rule worth stating loudly: ``local_only = true`` is a hard failure, not a
warning. If it is set and any role points at a provider that would send data off
the machine, loading the configuration raises. A privacy switch that merely warns
is not a privacy switch.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from insightsmith.engine import Engine
from insightsmith.errors import ConfigError
from insightsmith.execution.isolation import Isolation

if sys.version_info >= (3, 11):  # pragma: no cover - trivial version shim
    import tomllib
else:  # pragma: no cover - trivial version shim
    import tomli as tomllib

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_NUM_CTX",
    "DEFAULT_OLLAMA_TIMEOUT",
    "Budget",
    "Config",
    "OllamaSettings",
    "SandboxSettings",
    "config_path",
    "ensure_config",
    "load_config",
]

DEFAULT_CONFIG_PATH: Final = Path.home() / ".insightsmith" / "config.toml"
#: Roles the router knows about. Config may name a subset.
ROLES: Final = ("planner", "coder", "critic", "cheap", "vision", "reasoner", "embed")

#: Role names the README once documented. 0.9 read them with a warning; from
#: 1.0.0 they are refused, with the name that replaced them.
_RENAMED_ROLES: Final = {"ideation": "planner", "narrator": "cheap"}
#: Every key the loader reads, frozen at 1.0.0. Anything else is a typo or a
#: key in the wrong table, and is an error: a setting that silently does nothing
#: is worse than one that refuses to load.
_TOP_LEVEL_KEYS: Final = frozenset(
    {"engine", "local_only", "roles", "budget", "base_urls", "ollama", "sandbox"}
)
_BUDGET_KEYS: Final = frozenset({"max_usd_per_session", "local_only"})
_OLLAMA_KEYS: Final = frozenset({"num_ctx", "timeout"})
_SANDBOX_KEYS: Final = frozenset({"isolation"})

#: The ``num_ctx`` every Ollama request asks for unless it needs more. Ollama
#: reloads the model whenever ``num_ctx`` changes, and sizing each request to its
#: prompt spent 26-74 % of all model time on reloads.
DEFAULT_NUM_CTX: Final = 8192
#: Seconds an Ollama request may take. Generous: a cold 8B model partially
#: offloaded to CPU is slow to first token, and a premature timeout looks like a
#: hang to the caller.
DEFAULT_OLLAMA_TIMEOUT: Final = 300.0

_DEFAULT_ROLES: Final[dict[str, str]] = {
    "planner": "ollama/qwen3:8b",
    "coder": "ollama/qwen3:8b",
    "critic": "ollama/qwen3:8b",
    "cheap": "ollama/qwen3:8b",
    "reasoner": "ollama/qwen3:8b",
}


@dataclass(slots=True)
class Budget:
    max_usd_per_session: float = 0.50
    local_only: bool = False


@dataclass(slots=True)
class OllamaSettings:
    num_ctx: int = DEFAULT_NUM_CTX
    timeout: float = DEFAULT_OLLAMA_TIMEOUT


@dataclass(slots=True)
class SandboxSettings:
    #: OS isolation for generated code: bubblewrap on Linux, where it works.
    isolation: Isolation = Isolation.AUTO


@dataclass(slots=True)
class Config:
    roles: dict[str, str] = field(default_factory=lambda: dict(_DEFAULT_ROLES))
    budget: Budget = field(default_factory=Budget)
    #: Which dataframe API generated code is written against.
    engine: Engine = Engine.POLARS
    #: Extra or overriding base URLs for OpenAI-compatible backends.
    base_urls: dict[str, str] = field(default_factory=dict)
    ollama: OllamaSettings = field(default_factory=OllamaSettings)
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)
    path: Path | None = None

    def model_for(self, role: str) -> str | None:
        return self.roles.get(role)


#: Written on first run. Commented rather than bare, because the file exists to
#: be edited and a reader should not have to find the docs to know what may go
#: in it. The values are the defaults, so writing it changes nothing by itself.
_TEMPLATE: Final = """\
# insightsmith configuration.
#
# Every role may name a different model. Routing a cheap question and planning an
# analysis are different jobs, and your machine may afford one but not the other.
# `ismith doctor` reports what actually fits; `ismith models` shows what each
# role resolves to now.

# Which dataframe API generated code is written against: polars, pandas or
# fireducks. Polars is the default and the only one with no platform caveat.
# It is a top-level key, so it stays above [roles].
# engine = "polars"

[roles]
{roles}

[budget]
# Spend ceiling for one session, counted only for providers that charge.
max_usd_per_session = 0.50

# Set true to refuse any provider that would send data off this machine. It is a
# hard failure, not a warning: configuration will not load if a role points at a
# remote model.
local_only = false

[ollama]
# The context every request asks Ollama for. Ollama reloads the model whenever
# it changes, so it stays fixed; a request that needs more still gets more. A
# lower value saves memory on small machines: at 8192 tokens qwen3:8b's KV cache
# is about 1.2 GB.
# num_ctx = 8192

# Seconds to wait for a reply. Raise it on a slow or busy machine. Loading the
# model before the first question gets three times as long.
# timeout = 300

[sandbox]
# On Linux, generated code runs inside bubblewrap when it is installed: no
# network, and none of your files except its own scratch folder. "auto" uses it
# when it works and says so when it does not, "required" refuses to run code
# without it, and "off" never uses it. macOS and Windows have no such layer.
# isolation = "auto"
"""


def config_path(path: Path | None = None, *, environ: Mapping[str, str] | None = None) -> Path:
    """Where configuration lives, by the same rules for reading and for writing.

    ``INSIGHTSMITH_CONFIG`` has to win in both, or creating a file and loading it
    can disagree about which file they mean.
    """
    if path is not None:
        return Path(path)
    env = os.environ if environ is None else environ
    return Path(env.get("INSIGHTSMITH_CONFIG", DEFAULT_CONFIG_PATH))


def ensure_config(
    path: Path | None = None,
    *,
    roles: dict[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, bool]:
    """Write a commented default configuration if there is none.

    Returns the path and whether it had to be created. Loading deliberately does
    not do this: a function that reads should not write, and the ``Consultant``
    API has no business creating files in someone's home directory. The CLI calls
    it, because a first run with no file is exactly when a worked example helps.

    Raises:
        ConfigError: if the file cannot be written.
    """
    target = config_path(path, environ=environ)
    if target.exists():
        return target, False

    chosen = roles or _DEFAULT_ROLES
    body = "\n".join(f'{role:<9}= "{model}"' for role, model in chosen.items())
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_TEMPLATE.format(roles=body), encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not create {target}: {exc}") from exc
    return target, True


def load_config(path: Path | None = None, *, environ: Mapping[str, str] | None = None) -> Config:
    """Load configuration, falling back to defaults when the file is absent.

    Raises:
        ConfigError: if the file is malformed, or if ``local_only`` is set while a
            role points at a provider that would send data off the machine.
    """
    env = os.environ if environ is None else environ
    target = config_path(path, environ=env)

    payload: dict[str, Any] = {}
    if target.is_file():
        try:
            payload = tomllib.loads(target.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, OSError) as exc:
            raise ConfigError(f"could not read {target}: {exc}") from exc

    _check_keys(target, None, payload, _TOP_LEVEL_KEYS)

    given = _table(target, payload, "roles")
    roles = dict(_DEFAULT_ROLES)
    for role, model in given.items():
        if not isinstance(model, str):
            raise ConfigError(f"roles.{role} must be a string, got {type(model).__name__}")
        if role in _RENAMED_ROLES:
            raise ConfigError(
                f"{target}: roles.{role} is no longer read. It is roles.{_RENAMED_ROLES[role]} now"
            )
        if role not in ROLES:
            raise ConfigError(f"{target}: unknown role {role!r}. The roles are: {', '.join(ROLES)}")
        roles[role] = model

    raw_budget = _table(target, payload, "budget")
    if "engine" in raw_budget:
        raise ConfigError(
            f"{target}: engine is set under [budget]. It belongs at the top level, above [roles]"
        )
    _check_keys(target, "budget", raw_budget, _BUDGET_KEYS)
    budget = Budget(
        max_usd_per_session=float(raw_budget.get("max_usd_per_session", 0.50)),
        local_only=bool(raw_budget.get("local_only", False)),
    )
    # Any one of the three places turns it on. The README showed it at the top
    # level, and a privacy switch written where the docs said must not be ignored.
    if bool(payload.get("local_only", False)):
        budget.local_only = True
    if env.get("INSIGHTSMITH_LOCAL_ONLY", "").lower() in {"1", "true", "yes"}:
        budget.local_only = True

    raw_engine = payload.get("engine")
    if raw_engine is None:
        raw_engine = Engine.POLARS.value
    try:
        engine = Engine(str(raw_engine))
    except ValueError as exc:
        known = ", ".join(sorted(member.value for member in Engine))
        raise ConfigError(f"engine must be one of {known}, got {raw_engine!r}") from exc

    raw_ollama = _table(target, payload, "ollama")
    _check_keys(target, "ollama", raw_ollama, _OLLAMA_KEYS)
    num_ctx = raw_ollama.get("num_ctx", DEFAULT_NUM_CTX)
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
        raise ConfigError(f"{target}: ollama.num_ctx must be a positive whole number")
    timeout = raw_ollama.get("timeout", DEFAULT_OLLAMA_TIMEOUT)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ConfigError(f"{target}: ollama.timeout must be a positive number of seconds")

    raw_sandbox = _table(target, payload, "sandbox")
    _check_keys(target, "sandbox", raw_sandbox, _SANDBOX_KEYS)
    raw_isolation = raw_sandbox.get("isolation", Isolation.AUTO.value)
    try:
        isolation = Isolation(str(raw_isolation))
    except ValueError as exc:
        known = ", ".join(member.value for member in Isolation)
        raise ConfigError(
            f"{target}: sandbox.isolation must be one of {known}, got {raw_isolation!r}"
        ) from exc

    config = Config(
        roles=roles,
        budget=budget,
        engine=engine,
        base_urls=dict(_table(target, payload, "base_urls")),
        ollama=OllamaSettings(num_ctx=num_ctx, timeout=float(timeout)),
        sandbox=SandboxSettings(isolation=isolation),
        path=target if target.is_file() else None,
    )
    _enforce_local_only(config, env)
    return config


def _table(target: Path, payload: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """``[name]`` from the file, empty when absent.

    Raises:
        ConfigError: if ``name`` was written as a plain value, not a table.
    """
    value = payload.get(name)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{target}: {name} must be a table, written as [{name}] on its own line")
    return value


def _check_keys(
    target: Path, table: str | None, raw: Mapping[str, Any], known: frozenset[str]
) -> None:
    """Refuse a key the loader does not read, and say which ones it does."""
    for key in raw:
        if key not in known:
            name = f"{table}.{key}" if table else key
            where = f"of [{table}]" if table else "at the top level"
            raise ConfigError(
                f"{target}: unknown key {name!r}. The keys {where} are: {', '.join(sorted(known))}"
            )


def _enforce_local_only(config: Config, environ: Mapping[str, str]) -> None:
    """Hard-fail rather than quietly downgrading the guarantee."""
    if not config.budget.local_only:
        return
    # Imported here so config stays importable without the provider layer.
    from insightsmith.llm.registry import is_local_model, resolve_base_url

    def where(model: str) -> str:
        url = resolve_base_url(model.partition("/")[0], base_urls=config.base_urls, environ=environ)
        return f"{model} at {url}" if url else model

    offenders = sorted(
        f"{role} = {where(model)}"
        for role, model in config.roles.items()
        if not is_local_model(model, base_urls=config.base_urls, environ=environ)
    )
    if offenders:
        raise ConfigError(
            "local_only is set but these roles use a remote provider: "
            + "; ".join(offenders)
            + ". Point them at a local provider or clear local_only."
        )
