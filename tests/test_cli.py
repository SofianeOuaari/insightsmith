"""CLI tests, driven through typer's runner so exit codes are real."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from insightsmith import __version__
from insightsmith.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "look" in result.stdout


def test_help_describes_what_ismith_does_now() -> None:
    # Written when only profiling existed, it still said so after ask, chat and forge.
    text = " ".join(runner.invoke(app, ["--help"]).stdout.split())
    assert "so far" not in text
    assert "answers questions" in text
    assert "forges a report" in text


@pytest.mark.parametrize("command", ["look", "ask", "forge"])
def test_a_path_that_is_not_a_file_is_said_in_words(command: str, tmp_path: Path) -> None:
    # Both used to print the bare path after "error:", which says nothing.
    extra = ["what is the total?"] if command == "ask" else []
    missing = runner.invoke(app, [command, str(tmp_path / "nope.csv"), *extra])
    folder = runner.invoke(app, [command, str(tmp_path), *extra])
    assert missing.exit_code == folder.exit_code == 1
    assert "no such file" in " ".join(missing.stderr.split())
    assert "is a folder, not a data file" in " ".join(folder.stderr.split())


def test_look_renders_tables(samples: dict[str, Path]) -> None:
    result = runner.invoke(app, ["look", str(samples["csv"])])
    assert result.exit_code == 0
    assert "csv" in result.stdout
    assert "columns" in result.stdout
    assert "region" in result.stdout


def test_look_surfaces_assumptions_for_the_german_csv(samples: dict[str, Path]) -> None:
    result = runner.invoke(app, ["look", str(samples["german_csv"])])
    assert result.exit_code == 0
    assert "cp1252" in result.stdout


def test_look_reports_quality_notes(samples: dict[str, Path]) -> None:
    result = runner.invoke(app, ["look", str(samples["messy"])])
    assert result.exit_code == 0
    assert "quality notes" in result.stdout


def test_look_json_is_valid_and_complete(samples: dict[str, Path]) -> None:
    result = runner.invoke(app, ["look", str(samples["csv"]), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["n_rows"] == 3
    assert payload["n_columns"] == 3
    assert payload["estimated"] is False
    assert payload["source"]["format"] == "csv"
    assert [c["schema"]["name"] for c in payload["columns"]] == ["region", "units", "revenue"]


def test_look_json_has_no_unserialisable_leftovers(samples: dict[str, Path]) -> None:
    """Enums, Paths and dataclasses must all flatten — no reprs in the output."""
    result = runner.invoke(app, ["look", str(samples["messy"]), "--json"])
    assert "object at 0x" not in result.stdout
    assert "SemanticType." not in result.stdout


def test_unsupported_format_exits_nonzero_with_a_reason(samples: dict[str, Path]) -> None:
    result = runner.invoke(app, ["look", str(samples["sqlite"])])
    assert result.exit_code == 1
    assert "sqlite" in result.output


def test_missing_file_exits_nonzero(tmp_path: Path) -> None:
    result = runner.invoke(app, ["look", str(tmp_path / "nope.csv")])
    assert result.exit_code != 0


def test_doctor_runs_on_whatever_machine_it_finds(monkeypatch) -> None:
    """No hardware is touched: the collectors are stubbed, the maths is real."""
    from insightsmith.hardware.probe import CpuInfo, MemoryInfo, SystemInfo

    system = SystemInfo(
        os_name="Linux",
        os_release="6.8.0",
        arch="x86_64",
        cpu=CpuInfo(model="Test CPU", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_gb=32.0, available_gb=16.0),
        disk_free_gb=500.0,
    )
    monkeypatch.setattr("insightsmith.cli.probe_system", lambda: system)
    monkeypatch.setattr("insightsmith.cli.detect_accelerators", lambda _: [])
    monkeypatch.setattr("insightsmith.cli.detect_installed_models", list)

    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Test CPU" in result.stdout
    assert "none detected" in result.stdout
    assert "kv cache" in result.stdout


def test_doctor_json(monkeypatch) -> None:
    from insightsmith.hardware.probe import CpuInfo, MemoryInfo, SystemInfo

    system = SystemInfo(
        os_name="Linux",
        os_release="6.8.0",
        arch="x86_64",
        cpu=CpuInfo(model="Test CPU", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_gb=32.0, available_gb=16.0),
        disk_free_gb=500.0,
    )
    monkeypatch.setattr("insightsmith.cli.probe_system", lambda: system)
    monkeypatch.setattr("insightsmith.cli.detect_accelerators", lambda _: [])
    monkeypatch.setattr("insightsmith.cli.detect_installed_models", list)

    result = runner.invoke(app, ["doctor", "--json", "--context", "4096"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["context"] == 4096
    assert payload["system"]["cpu"]["model"] == "Test CPU"
    assert payload["recommendations"]
    fit = payload["recommendations"][0]["fit"]
    assert fit["weights_gb"] > 0
    assert fit["kv_cache_gb"] > 0


def test_doctor_says_unknown_rather_than_inventing_a_throughput(monkeypatch) -> None:
    """An unlisted device must print "unknown", never a plausible-looking number."""
    from insightsmith.hardware.accel import Accelerator, Vendor
    from insightsmith.hardware.probe import CpuInfo, MemoryInfo, SystemInfo

    system = SystemInfo(
        os_name="Linux",
        os_release="6.8.0",
        arch="x86_64",
        cpu=CpuInfo(model="Test CPU", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_gb=32.0, available_gb=16.0),
        disk_free_gb=500.0,
    )
    unlisted = Accelerator(
        vendor=Vendor.NVIDIA, name="NVIDIA RTX A2000 Laptop GPU", memory_total_gb=24.0
    )
    monkeypatch.setattr("insightsmith.cli.probe_system", lambda: system)
    monkeypatch.setattr("insightsmith.cli.detect_accelerators", lambda _: [unlisted])
    monkeypatch.setattr("insightsmith.cli.detect_installed_models", list)

    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "unknown" in result.stdout
    # rich wraps the disclaimer, so compare on collapsed whitespace.
    assert "not measured on this machine" in " ".join(result.stdout.split())


@pytest.fixture
def stub_ollama(monkeypatch):
    """Replace every Ollama construction with a MockTransport-backed one.

    load_config merges defaults, so roles the test config never mentions still
    resolve to ollama/... — stubbing only the configured role would leave those
    opening real sockets.
    """
    import httpx

    from insightsmith.llm.ollama import OllamaProvider

    clients: list[httpx.Client] = []

    def install(show: dict) -> None:
        client = httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=show))
        )
        clients.append(client)
        monkeypatch.setattr(
            "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
        )

    yield install
    for client in clients:
        client.close()


def test_models_lists_roles(tmp_path: Path, monkeypatch, stub_ollama) -> None:
    stub_ollama(
        {"capabilities": ["completion", "tools"], "model_info": {"q.context_length": 40960}}
    )
    config = tmp_path / "config.toml"
    config.write_text('[roles]\nplanner = "ollama/qwen3:8b"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))

    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "planner" in result.stdout
    assert "local" in result.stdout
    assert "tool calling" in result.stdout


def test_models_json(tmp_path: Path, monkeypatch, stub_ollama) -> None:
    stub_ollama({"capabilities": ["completion"], "model_info": {"q.context_length": 8192}})
    config = tmp_path / "config.toml"
    config.write_text('[roles]\nplanner = "ollama/llama3.2:3b"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))

    result = runner.invoke(app, ["models", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    planner = next(r for r in payload["roles"] if r["role"] == "planner")
    # No tool-calling, so it must have chosen a degraded strategy rather than fail.
    assert planner["tool_calling"] is False
    assert planner["strategy"] in {"json_mode", "prompted_json"}


def test_models_reports_local_only_violation_and_exits_nonzero(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        '[roles]\nplanner = "openai/gpt-4o-mini"\n\n[budget]\nlocal_only = true\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))

    result = runner.invoke(app, ["models"])
    assert result.exit_code == 1
    assert "local_only" in result.output


def test_models_marks_an_unreachable_provider_without_crashing(
    tmp_path: Path, monkeypatch, stub_ollama
) -> None:
    """A missing API key must be reported per role, not abort the whole command."""
    stub_ollama({"capabilities": ["completion"], "model_info": {"q.context_length": 8192}})
    config = tmp_path / "config.toml"
    config.write_text('[roles]\nplanner = "openai/gpt-4o-mini"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "unreachable" in result.stdout


def test_look_card_shows_what_a_model_would_see(samples: dict[str, Path]) -> None:
    result = runner.invoke(app, ["look", str(samples["csv"]), "--card"])
    assert result.exit_code == 0
    assert "dataset card" in result.stdout
    assert "hash" in result.stdout


def test_look_ideas(tmp_path: Path, monkeypatch, stub_ollama) -> None:
    import httpx

    from insightsmith.llm.ollama import OllamaProvider

    body = '{"ideas": [{"question": "Which region earns most?", "rationale": "r", '
    body += '"method": "group by region", "columns": ["region", "revenue"], '
    body += '"expected_artifact": "chart", "effort": "low"}]}'

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"q.context_length": 8192}},
            )
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
    )
    config = tmp_path / "config.toml"
    config.write_text('[roles]\nplanner = "ollama/test"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))

    data = tmp_path / "sales.csv"
    data.write_text("region,revenue\nnorth,120\nsouth,80\neast,95\nwest,60\n", encoding="utf-8")
    result = runner.invoke(app, ["look", str(data), "--ideas"])
    client.close()

    assert result.exit_code == 0
    assert "analysis ideas" in result.stdout
    assert "Which region earns most?" in result.stdout


def test_unparseable_content_fails_cleanly_not_with_a_traceback(tmp_path: Path) -> None:
    """Text that sniffs as CSV but will not parse must not dump a polars stack."""
    path = tmp_path / "script.sh"
    path.write_text(
        'case "$msg" in\n"a quoted thing"*)\n  echo one\n  ;;\nesac\n', encoding="utf-8"
    )
    result = runner.invoke(app, ["look", str(path)])
    assert result.exit_code == 1
    assert "could not parse" in result.output
    assert "Traceback" not in result.output
    assert "confidence" in result.output


def test_extra_is_named_in_the_missing_dependency_message(monkeypatch, tmp_path: Path) -> None:
    """rich must not eat the `[excel]` in the suggested pip command."""
    from insightsmith.errors import MissingDependencyError

    def boom(*_: object, **__: object) -> None:
        raise MissingDependencyError("fastexcel", "excel", purpose="reading spreadsheets")

    monkeypatch.setattr("insightsmith.cli.profile_with_sample", boom)
    path = tmp_path / "book.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    result = runner.invoke(app, ["look", str(path)])
    assert result.exit_code == 1
    assert "insightsmith[excel]" in result.output


def _stub_ideas_provider(monkeypatch, count: int = 12):
    """A model that always offers `count` valid ideas, so the cap is what limits."""
    import httpx

    from insightsmith.llm.ollama import OllamaProvider

    ideas = [
        {
            "question": f"Question {i}?",
            "rationale": "r",
            "method": "m",
            "columns": ["region"],
            "expected_artifact": "table",
            "effort": "low",
        }
        for i in range(count)
    ]
    body = json.dumps({"ideas": ideas})

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"q.context_length": 8192}},
            )
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
    )
    return client


def _ideas_fixture(tmp_path: Path, monkeypatch) -> Path:
    config = tmp_path / "config.toml"
    config.write_text('[roles]\nplanner = "ollama/test"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))
    data = tmp_path / "sales.csv"
    data.write_text("region,revenue\nnorth,120\nsouth,80\neast,95\n", encoding="utf-8")
    return data


def test_max_ideas_caps_how_many_come_back(tmp_path: Path, monkeypatch) -> None:
    client = _stub_ideas_provider(monkeypatch)
    data = _ideas_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["look", str(data), "--ideas", "--max-ideas", "3", "--json"])
    client.close()
    assert result.exit_code == 0
    assert len(json.loads(result.stdout)["ideas"]) == 3


def test_max_ideas_has_a_short_form(tmp_path: Path, monkeypatch) -> None:
    client = _stub_ideas_provider(monkeypatch)
    data = _ideas_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["look", str(data), "-n", "2", "--json"])
    client.close()
    assert result.exit_code == 0
    assert len(json.loads(result.stdout)["ideas"]) == 2


def test_a_count_alone_implies_ideas(tmp_path: Path, monkeypatch) -> None:
    """Otherwise --max-ideas would be accepted and silently ignored."""
    client = _stub_ideas_provider(monkeypatch)
    data = _ideas_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["look", str(data), "--max-ideas", "1", "--json"])
    client.close()
    assert result.exit_code == 0
    assert len(json.loads(result.stdout)["ideas"]) == 1


def test_the_default_is_eight(tmp_path: Path, monkeypatch) -> None:
    client = _stub_ideas_provider(monkeypatch)
    data = _ideas_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["look", str(data), "--ideas", "--json"])
    client.close()
    assert result.exit_code == 0
    assert len(json.loads(result.stdout)["ideas"]) == 8


def test_a_nonsensical_count_is_rejected(tmp_path: Path, monkeypatch) -> None:
    data = _ideas_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["look", str(data), "-n", "0"])
    assert result.exit_code != 0


def test_no_ideas_flag_means_no_model_is_contacted(samples: dict[str, Path]) -> None:
    """Plain `look` must stay offline; the autouse guard fails any real request."""
    result = runner.invoke(app, ["look", str(samples["csv"])])
    assert result.exit_code == 0
    assert "analysis ideas" not in result.stdout


def _stub_coder(monkeypatch, code: str):
    import httpx

    from insightsmith.llm.ollama import OllamaProvider

    body = json.dumps({"code": code, "explanation": "does the thing"})

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"q.context_length": 8192}},
            )
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
    )
    return client


def _ask_fixture(tmp_path: Path, monkeypatch) -> Path:
    config = tmp_path / "config.toml"
    config.write_text('[roles]\ncoder = "ollama/test"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))
    data = tmp_path / "sales.csv"
    data.write_text("region,revenue\nnorth,120\nsouth,80\neast,95\n", encoding="utf-8")
    return data


def test_ask_returns_a_number(tmp_path: Path, monkeypatch) -> None:
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "total revenue?"])
    client.close()
    assert result.exit_code == 0
    assert "295" in result.stdout
    assert "code" in result.stdout


def test_ask_json(tmp_path: Path, monkeypatch) -> None:
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["value"] == 295.0
    assert payload["attempts"] == 1
    assert "df" in payload["code"]


def test_ask_renders_a_table_for_a_frame(tmp_path: Path, monkeypatch) -> None:
    client = _stub_coder(monkeypatch, "result = df.sort('revenue', descending=True).head(2)")
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "top two?"])
    client.close()
    assert result.exit_code == 0
    assert "north" in result.stdout


def test_ask_can_hide_the_code(tmp_path: Path, monkeypatch) -> None:
    client = _stub_coder(monkeypatch, "result = df.height")
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "rows?", "--no-code"])
    client.close()
    assert result.exit_code == 0
    assert "3" in result.stdout


def test_ask_fails_cleanly_when_the_model_cannot_do_it(tmp_path: Path, monkeypatch) -> None:
    client = _stub_coder(monkeypatch, "result = df['missing'].sum()")
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "impossible?"])
    client.close()
    assert result.exit_code == 1
    assert "could not answer" in result.output
    # The snippet's traceback is shown on purpose — it is the user's window into
    # what the model got wrong. What must not appear is our own stack.
    assert "snippet.py" in result.output
    assert "insightsmith/cli.py" not in result.output
    assert "insightsmith/agents" not in result.output


def test_a_first_run_writes_the_config_rather_than_describing_it(
    tmp_path: Path, monkeypatch, stub_ollama
) -> None:
    """Telling someone where a file goes and leaving them to write it is worse
    than writing a commented one, whose values are the defaults anyway."""
    stub_ollama({"capabilities": ["completion"], "model_info": {"q.context_length": 8192}})
    target = tmp_path / "nested" / "config.toml"
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(target))

    result = runner.invoke(app, ["models"])

    assert result.exit_code == 0
    assert target.exists(), "the first run should have created it"
    assert "[roles]" in target.read_text(encoding="utf-8")
    flat = " ".join(result.stdout.split())
    assert "created" in flat
    assert "none found" not in flat


def test_a_config_that_cannot_be_written_is_not_fatal(
    tmp_path: Path, monkeypatch, stub_ollama
) -> None:
    """A read-only home is a reason to fall back to defaults, not to stop."""
    stub_ollama({"capabilities": ["completion"], "model_info": {"q.context_length": 8192}})
    blocked = tmp_path / "file-in-the-way"
    blocked.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(blocked / "config.toml"))

    result = runner.invoke(app, ["models"])

    assert result.exit_code == 0
    flat = " ".join(result.stdout.split())
    assert "none found" in flat


def test_ask_can_be_told_to_skip_the_polars_reference() -> None:
    """Read off the declared parameters, not the rendered help.

    rich wraps the help table to the terminal it finds, so a `--guide/--no-guide`
    pair splits across lines at some widths and not others — which makes a
    substring check on the output a test of the CI runner's width.
    """
    ask = get_command(app).commands["ask"]  # type: ignore[attr-defined]
    flags = {name for param in ask.params for name in (*param.opts, *param.secondary_opts)}
    assert {"--guide", "--no-guide"} <= flags


def test_init_creates_the_config_and_says_so(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr("insightsmith.cli.shutil.which", lambda _: None)

    result = runner.invoke(app, ["init"])

    assert result.exit_code == 0
    assert (tmp_path / "config.toml").exists()
    assert "created" in result.stdout


def test_init_says_how_to_install_ollama_for_this_platform(tmp_path: Path, monkeypatch) -> None:
    """A generic docs link is the fallback, not the answer."""
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr("insightsmith.cli.shutil.which", lambda _: None)
    monkeypatch.setattr("insightsmith.cli.platform.system", lambda: "Linux")

    result = runner.invoke(app, ["init"])

    # The warning goes to stderr and the instruction to stdout, so read both.
    flat = " ".join(result.output.split())
    assert "ollama.com/install.sh" in flat
    assert "ismith init" in flat, "it has to say what to do next"


def test_init_falls_back_to_the_docs_on_an_unknown_platform(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr("insightsmith.cli.shutil.which", lambda _: None)
    monkeypatch.setattr("insightsmith.cli.platform.system", lambda: "Haiku")

    result = runner.invoke(app, ["init"])

    assert "ollama.com/download" in " ".join(result.stdout.split())


def test_init_lists_what_fits_and_what_is_missing(tmp_path: Path, monkeypatch) -> None:
    """The point of init over `ollama pull` is choosing models the machine can run."""
    from insightsmith.hardware.probe import CpuInfo, MemoryInfo, SystemInfo

    system = SystemInfo(
        os_name="Linux",
        os_release="6.8.0",
        arch="x86_64",
        cpu=CpuInfo(model="Test CPU", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_gb=64.0, available_gb=32.0),
        disk_free_gb=500.0,
    )
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr("insightsmith.cli.shutil.which", lambda _: "/usr/bin/ollama")
    monkeypatch.setattr("insightsmith.cli.probe_system", lambda: system)
    monkeypatch.setattr("insightsmith.cli.detect_accelerators", lambda _: [])
    monkeypatch.setattr("insightsmith.cli.detect_installed_models", list)

    result = runner.invoke(app, ["init", "--no-pull"])

    assert result.exit_code == 0
    flat = " ".join(result.stdout.split())
    assert "what fits this machine" in flat
    assert "ollama pull" in flat, "with nothing installed it must say how to fetch them"


def test_init_pulls_nothing_without_consent(tmp_path: Path, monkeypatch) -> None:
    """A model is gigabytes; downloading one must be asked for."""
    from insightsmith.hardware.probe import CpuInfo, MemoryInfo, SystemInfo

    system = SystemInfo(
        os_name="Linux",
        os_release="6.8.0",
        arch="x86_64",
        cpu=CpuInfo(model="Test CPU", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_gb=64.0, available_gb=32.0),
        disk_free_gb=500.0,
    )
    pulled: list[list[str]] = []
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr("insightsmith.cli.shutil.which", lambda _: "/usr/bin/ollama")
    monkeypatch.setattr("insightsmith.cli.probe_system", lambda: system)
    monkeypatch.setattr("insightsmith.cli.detect_accelerators", lambda _: [])
    monkeypatch.setattr("insightsmith.cli.detect_installed_models", list)
    monkeypatch.setattr(
        "insightsmith.cli.stream_command", lambda cmd, **_: pulled.append(list(cmd)) or True
    )

    declined = runner.invoke(app, ["init"], input="n\n")
    assert declined.exit_code == 0
    assert pulled == [], "declining must download nothing"

    runner.invoke(app, ["init", "--yes"])
    assert pulled, "--yes should have pulled"
    assert all(cmd[:2] == ["ollama", "pull"] for cmd in pulled)


def _params(name: str) -> dict[str, object]:
    """A command's declared typer params, read off the callback.

    Read from the declaration rather than from rendered help text: rich wraps
    and hyphenates the help output, so asserting on it tests the terminal width.
    """
    command = next(c for c in app.registered_commands if (c.name or c.callback.__name__) == name)
    return {"callback": command.callback, "hidden": command.hidden}


def test_forge_is_aliased_as_report_so_nobody_has_to_guess() -> None:
    """§1 asks for the alias by name, and asks that it stay out of the help."""
    forge = _params("forge")
    alias = _params("report")

    assert alias["callback"] is forge["callback"], "aliased, not duplicated, so they cannot drift"
    assert alias["hidden"] and not forge["hidden"]


def test_forge_writes_every_surface_but_pdf_by_default(samples: dict[str, Path]) -> None:
    """The three that need no system libraries are unconditional."""
    import inspect

    from insightsmith.cli import forge

    defaults = {
        name: parameter.default for name, parameter in inspect.signature(forge).parameters.items()
    }

    assert defaults["notebook"] is True
    assert defaults["pdf"] is False, "weasyprint needs pango and cairo; it cannot be the default"
    assert defaults["chart"] is True and defaults["critique"] is True


def test_ask_json_with_a_chart_prints_nothing_but_the_json(tmp_path: Path, monkeypatch) -> None:
    """# FIXES B8: the chart's status line went to stdout, ahead of the JSON."""
    pytest.importorskip("matplotlib")
    client = _stub_coder(monkeypatch, "result = df.sort('revenue')")
    data = _ask_fixture(tmp_path, monkeypatch)
    out = tmp_path / "figures"
    result = runner.invoke(
        app, ["ask", str(data), "revenue by region?", "--json", "--chart", "--out", str(out)]
    )
    client.close()

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["artifacts"], result.stderr
    assert "chart" in result.stderr


def test_ask_json_on_a_first_run_prints_nothing_but_the_json(tmp_path: Path, monkeypatch) -> None:
    """# FIXES B8: "created <config>" is a status line too."""
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(tmp_path / "fresh" / "config.toml"))
    result = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["value"] == 295.0
    assert "created" in result.stderr


def test_ask_json_with_approve_prints_nothing_but_the_json(tmp_path: Path, monkeypatch) -> None:
    """# FIXES B8: the code panel and the prompt go to stderr."""
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "total?", "--json", "--approve"], input="y\n")
    client.close()

    assert result.exit_code == 0, result.output
    # The runner echoes the typed answer into stdout, where a terminal would not.
    assert json.loads(result.stdout.replace("y\n", "", 1))["value"] == 295.0
    assert "Run this?" in result.stderr and "about to run" in result.stderr


def test_ask_tells_the_narrator_an_attempt_was_refused(tmp_path: Path, monkeypatch) -> None:
    # FIXES Q5
    import httpx

    from insightsmith.agents.narrator import NarratorAgent
    from insightsmith.llm.ollama import OllamaProvider

    replies = [
        json.dumps({"code": "import os\nresult = os.listdir('.')"}),
        json.dumps({"code": "result = []"}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"q.context_length": 8192}},
            )
        if request.url.path != "/api/chat":
            return httpx.Response(200, json={"models": [], "response": "", "done": True})
        body = replies.pop(0) if len(replies) > 1 else replies[0]
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
    )
    seen: dict[str, object] = {}

    def narrate(self: NarratorAgent, question: str, **kwargs: object) -> str:
        seen.update(kwargs)
        return "could not be answered"

    monkeypatch.setattr(NarratorAgent, "narrate", narrate)
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "which files are here?", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    assert seen["refused"] is True


def test_forge_puts_findings_on_tiny_groups_after_the_rest() -> None:
    # FIXES Q8
    """A headline finding resting on groups of one is not a headline."""
    from insightsmith.cli import _ranked_findings
    from insightsmith.critique import Caveat, Critique, Severity, Verdict
    from insightsmith.report import Finding

    def finding(question: str, *codes: str) -> Finding:
        caveats = [Caveat(code, Severity.WARNING, code) for code in codes]
        return Finding(
            question=question,
            code="x",
            critique=Critique(
                verdict=Verdict.QUALIFIED if caveats else Verdict.SOUND, caveats=caveats
            ),
        )

    tiny = finding("by store", "tiny-groups")
    single = finding("by city", "singleton-groups")
    plain = finding("by region")
    skewed = finding("by month", "mean-on-skewed")

    ranked = _ranked_findings([tiny, plain, single, skewed])

    assert [f.question for f in ranked] == ["by region", "by month", "by store", "by city"]
    assert [f.question for f in _ranked_findings([tiny, plain])] == ["by region", "by store"]


def test_ask_loads_the_model_before_the_first_question(tmp_path: Path, monkeypatch) -> None:
    # FIXES Q11
    import httpx

    from insightsmith.llm.ollama import OllamaProvider

    paths: list[str] = []
    body = json.dumps({"code": "result = float(df['revenue'].sum())"})

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"q.context_length": 8192}},
            )
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "", "done": True})
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
    )
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    assert "/api/generate" in paths
    assert paths.index("/api/generate") < paths.index("/api/chat")
    assert "loading" in result.stderr
    assert json.loads(result.stdout)["value"] == 295.0


def test_ask_skips_the_warm_up_when_the_model_is_loaded(tmp_path: Path, monkeypatch) -> None:
    # FIXES Q11
    import httpx

    from insightsmith.llm.ollama import OllamaProvider

    paths: list[str] = []
    body = json.dumps({"code": "result = float(df['revenue'].sum())"})

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"q.context_length": 8192}},
            )
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "test"}]})
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
    )
    data = _ask_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    assert "/api/generate" not in paths
    assert "loading" not in result.stderr


def test_forge_with_approve_runs_nothing_the_user_declines(tmp_path: Path, monkeypatch) -> None:
    # FIXES Q12
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)
    ran: list[str] = []
    monkeypatch.setattr("insightsmith.agents.coder.run", lambda code, *a, **k: ran.append(code))

    result = runner.invoke(
        app,
        ["forge", str(data), "total revenue?", "--approve", "--out", str(tmp_path / "out")],
        input="n\n",
    )
    client.close()

    assert ran == []
    assert "about to run" in result.output
    assert result.exit_code == 1, "every question was declined, so there is nothing to report"


def test_chat_with_approve_asks_before_running(tmp_path: Path, monkeypatch) -> None:
    # FIXES Q12
    data = _ask_fixture(tmp_path, monkeypatch)
    client = _stub_coder(monkeypatch, "result = 1")
    seen: dict[str, object] = {}
    monkeypatch.setattr("insightsmith.cli.repl.run", lambda state, **kwargs: seen.update(kwargs))

    result = runner.invoke(app, ["chat", str(data), "--approve"])
    assert result.exit_code == 0, result.output
    assert callable(seen["confirm"])

    seen.clear()
    result = runner.invoke(app, ["chat", str(data)])
    client.close()
    assert result.exit_code == 0, result.output
    assert seen["confirm"] is None, "without --approve nothing asks"


def test_a_count_of_eight_still_implies_ideas(tmp_path: Path, monkeypatch) -> None:
    """# FIXES B9: -n 8 equalled the default, so it was taken as no request at all."""
    client = _stub_ideas_provider(monkeypatch)
    data = _ideas_fixture(tmp_path, monkeypatch)
    result = runner.invoke(app, ["look", str(data), "-n", "8", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)["ideas"]) == 8


def test_an_empty_file_says_it_is_empty(samples: dict[str, Path]) -> None:
    """# FIXES B13: the sniffer knew the file was empty, and look said only that the
    format could not be determined."""
    result = runner.invoke(app, ["look", str(samples["empty"])])

    assert result.exit_code == 1
    assert "file is empty" in result.stderr
    assert "could not be determined" not in result.stderr


def test_an_unsound_answer_shows_its_verdict_before_the_table(monkeypatch) -> None:
    # FIXES Q13
    import polars as pl
    from rich.console import Console

    from insightsmith import cli
    from insightsmith.agents.coder import Answer
    from insightsmith.critique import Caveat, Critique, Severity, Verdict

    console = Console(width=100, record=True, force_terminal=False, no_color=True)
    monkeypatch.setattr(cli, "console", console)
    critique = Critique(
        verdict=Verdict.UNSOUND,
        caveats=[Caveat("non-finite", Severity.SERIOUS, "t holds 1 non-finite value(s)")],
    )
    answer = Answer(
        question="is the gap significant?",
        code="result = df",
        kind="frame",
        frame=pl.DataFrame({"statistic": [float("nan")]}),
        critique=critique,
    )

    cli._render_answer(answer, show_code=False, narrative="The gap is significant.")
    text = console.export_text()

    assert text.index("unsound") < text.index("statistic")
    assert text.index("non-finite value") < text.index("statistic")
    assert text.count("unsound") == 1, "the verdict is moved, not repeated"


def test_a_sound_answer_still_shows_its_verdict_last(monkeypatch) -> None:
    # FIXES Q13
    import polars as pl
    from rich.console import Console

    from insightsmith import cli
    from insightsmith.agents.coder import Answer
    from insightsmith.critique import Critique, Verdict

    console = Console(width=100, record=True, force_terminal=False, no_color=True)
    monkeypatch.setattr(cli, "console", console)
    answer = Answer(
        question="q",
        code="result = df",
        kind="frame",
        frame=pl.DataFrame({"statistic": [2.5]}),
        critique=Critique(verdict=Verdict.SOUND),
    )

    cli._render_answer(answer, show_code=False)
    text = console.export_text()

    assert text.index("statistic") < text.index("sound")


def _show_body(name: str) -> dict:
    path = Path(__file__).parent / "fixtures" / "ollama" / f"show_{name}.json"
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _laptop(monkeypatch) -> None:
    """16 GB in all, 9 GB of it free, no GPU. Nothing real is probed."""
    from insightsmith.hardware.probe import CpuInfo, MemoryInfo, SystemInfo

    system = SystemInfo(
        os_name="Linux",
        os_release="6.8.0",
        arch="x86_64",
        cpu=CpuInfo(model="Test CPU", physical_cores=8, logical_cores=16),
        memory=MemoryInfo(total_gb=16.0, available_gb=9.0),
        disk_free_gb=500.0,
    )
    monkeypatch.setattr("insightsmith.cli.probe_system", lambda: system)
    monkeypatch.setattr("insightsmith.cli.detect_accelerators", lambda _: [])


def _sized_ollama(monkeypatch, tmp_path: Path, model: str, show: dict, paths: list[str]):
    """Ollama as a mock that holds ``model`` with this shape. Nothing is pulled or loaded."""
    import httpx

    from insightsmith.llm.ollama import OllamaProvider

    body = json.dumps({"code": "result = float(df['revenue'].sum())"})

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/show":
            return httpx.Response(200, json=show)
        if request.url.path in ("/api/ps", "/api/tags"):
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "", "done": True})
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "insightsmith.llm.registry.OllamaProvider", lambda **_: OllamaProvider(client=client)
    )
    config = tmp_path / "config.toml"
    config.write_text(
        f'[roles]\ncoder = "ollama/{model}"\nplanner = "ollama/{model}"\n'
        f'cheap = "ollama/{model}"\ncritic = "ollama/{model}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))
    data = tmp_path / "sales.csv"
    data.write_text("region,revenue\nnorth,120\nsouth,80\neast,95\n", encoding="utf-8")
    return client, data


@pytest.mark.parametrize("command", ["ask", "chat", "forge"])
def test_a_model_too_big_for_free_memory_is_not_loaded(
    tmp_path: Path, monkeypatch, command: str
) -> None:
    # FIXES H2
    _laptop(monkeypatch)
    paths: list[str] = []
    client, data = _sized_ollama(monkeypatch, tmp_path, "qwen3:32b", _show_body("qwen3_32b"), paths)
    monkeypatch.setattr("insightsmith.cli.repl.run", lambda *a, **k: paths.append("repl"))
    argv = {
        "ask": ["ask", str(data), "total?"],
        "chat": ["chat", str(data)],
        "forge": ["forge", str(data), "total?", "--out", str(tmp_path / "out")],
    }[command]

    result = runner.invoke(app, argv)
    client.close()

    assert result.exit_code == 1
    assert "qwen3:32b needs about 24 GB; this machine has 9 GB free" in result.stderr
    assert "may freeze the machine" in result.stderr
    assert "--force" in result.stderr
    assert "/api/generate" not in paths and "/api/chat" not in paths and "repl" not in paths


def test_force_loads_a_model_that_does_not_fit(tmp_path: Path, monkeypatch) -> None:
    # FIXES H2
    _laptop(monkeypatch)
    paths: list[str] = []
    client, data = _sized_ollama(monkeypatch, tmp_path, "qwen3:32b", _show_body("qwen3_32b"), paths)

    result = runner.invoke(app, ["ask", str(data), "total?", "--json", "--force"])
    client.close()

    assert result.exit_code == 0, result.output
    assert "needs about 24 GB" in result.stderr, "it still says so"
    assert "/api/generate" in paths


def test_an_8b_model_on_the_same_machine_loads(tmp_path: Path, monkeypatch) -> None:
    # FIXES H2
    _laptop(monkeypatch)
    paths: list[str] = []
    client, data = _sized_ollama(monkeypatch, tmp_path, "qwen3:8b", _show_body("qwen3_8b"), paths)

    result = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    assert "needs about" not in result.stderr
    assert json.loads(result.stdout)["value"] == 295.0


def test_models_shows_what_each_configured_model_needs(
    tmp_path: Path, monkeypatch, stub_ollama
) -> None:
    # FIXES H2
    _laptop(monkeypatch)
    stub_ollama(_show_body("qwen3_32b"))
    config = tmp_path / "config.toml"
    config.write_text('[roles]\nplanner = "ollama/qwen3:32b"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))

    table = runner.invoke(app, ["models"])
    payload = json.loads(runner.invoke(app, ["models", "--json"]).stdout)

    assert table.exit_code == 0, table.output
    assert "24.0 GB" in table.stdout
    planner = next(r for r in payload["roles"] if r["role"] == "planner")
    assert planner["memory_gb"] == pytest.approx(24.0, abs=0.1)
    assert planner["fits_free_memory"] is False


def test_doctor_shows_what_the_configured_models_need(
    tmp_path: Path, monkeypatch, stub_ollama
) -> None:
    # FIXES H2
    _laptop(monkeypatch)
    monkeypatch.setattr("insightsmith.cli.detect_installed_models", lambda: ["qwen3:32b"])
    stub_ollama(_show_body("qwen3_32b"))
    config = tmp_path / "config.toml"
    config.write_text('[roles]\ncoder = "ollama/qwen3:32b"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))

    result = runner.invoke(app, ["doctor"])
    payload = json.loads(runner.invoke(app, ["doctor", "--json"]).stdout)

    assert result.exit_code == 0, result.output
    assert "configured models" in result.stdout
    assert "24.0 GB" in result.stdout
    coder = next(r for r in payload["configured"] if r["role"] == "coder")
    assert coder["model"] == "qwen3:32b" and coder["fits_free_memory"] is False


# --------------------------------------------------------------------------- #
# OS isolation of generated code
# --------------------------------------------------------------------------- #


def _no_isolation_here(monkeypatch) -> None:
    monkeypatch.setattr(
        "insightsmith.execution.isolation._probe",
        lambda: (None, "bubblewrap (bwrap) is not installed"),
    )


def _with_sandbox(config: Path, mode: str) -> None:
    config.write_text(
        config.read_text(encoding="utf-8") + f'\n[sandbox]\nisolation = "{mode}"\n',
        encoding="utf-8",
    )


@pytest.mark.parametrize("command", ["ask", "chat", "forge"])
def test_required_isolation_refuses_before_any_model_is_asked(
    tmp_path: Path, monkeypatch, command: str
) -> None:
    # FIXES X1
    _no_isolation_here(monkeypatch)
    _laptop(monkeypatch)
    paths: list[str] = []
    client, data = _sized_ollama(monkeypatch, tmp_path, "qwen3:8b", _show_body("qwen3_8b"), paths)
    _with_sandbox(tmp_path / "config.toml", "required")
    monkeypatch.setattr("insightsmith.cli.repl.run", lambda *a, **k: paths.append("repl"))
    argv = {
        "ask": ["ask", str(data), "total?"],
        "chat": ["chat", str(data)],
        "forge": ["forge", str(data), "total?", "--out", str(tmp_path / "out")],
    }[command]

    result = runner.invoke(app, argv)
    client.close()

    said = " ".join(result.stderr.split())  # rich wraps at the terminal width
    assert result.exit_code == 1
    assert 'isolation is "required"' in said
    assert "bubblewrap (bwrap) is not installed" in said
    assert paths == [], "nothing was sent to the model and no session started"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the notice is Linux-only")
def test_auto_says_once_on_linux_that_code_runs_without_isolation(
    tmp_path: Path, monkeypatch
) -> None:
    # FIXES X1
    _no_isolation_here(monkeypatch)
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)

    result = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    said = " ".join(result.stderr.split())  # rich wraps at the terminal width
    assert json.loads(result.stdout)["value"] == 295.0, "stdout is still only the JSON"
    assert said.count("without OS isolation") == 1
    assert "bubblewrap (bwrap) is not installed" in said


@pytest.mark.skipif(os.name == "nt", reason="sys.platform is faked as macOS")
def test_auto_says_nothing_where_isolation_cannot_be_installed(tmp_path: Path, monkeypatch) -> None:
    # FIXES X1
    monkeypatch.setattr(
        "insightsmith.execution.isolation._probe",
        lambda: (None, "OS isolation is available only on Linux"),
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)

    result = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()

    assert result.exit_code == 0, result.output
    assert "isolation" not in result.stderr


@pytest.mark.parametrize("command", ["ask", "forge"])
@pytest.mark.parametrize("mode", ["off", "required"])
def test_the_configured_isolation_reaches_the_sandbox(
    tmp_path: Path, monkeypatch, command: str, mode: str
) -> None:
    # FIXES X1
    from insightsmith.execution import Isolation, sandbox

    monkeypatch.setattr(
        "insightsmith.execution.isolation._probe", lambda: ("/nonexistent/bwrap", None)
    )
    seen: list[Isolation] = []

    def spy(code: str, frame, **kwargs):
        seen.append(kwargs["isolation"])
        return sandbox.run(code, frame, **{**kwargs, "isolation": Isolation.OFF})

    monkeypatch.setattr("insightsmith.agents.coder.run", spy)
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)
    _with_sandbox(tmp_path / "config.toml", mode)
    argv = {
        "ask": ["ask", str(data), "total?", "--json"],
        "forge": ["forge", str(data), "total?", "--out", str(tmp_path / "out")],
    }[command]

    runner.invoke(app, argv)
    client.close()

    assert seen and set(seen) == {Isolation(mode)}


def test_chat_keeps_the_configured_isolation_for_the_session(tmp_path: Path, monkeypatch) -> None:
    # FIXES X1
    from insightsmith.execution import Isolation

    data = _ask_fixture(tmp_path, monkeypatch)
    _with_sandbox(tmp_path / "config.toml", "off")
    client = _stub_coder(monkeypatch, "result = 1")
    states: list[object] = []
    monkeypatch.setattr("insightsmith.cli.repl.run", lambda state, **kwargs: states.append(state))

    result = runner.invoke(app, ["chat", str(data)])
    client.close()

    assert result.exit_code == 0, result.output
    assert [state.isolation for state in states] == [Isolation.OFF]


@pytest.mark.parametrize(
    "argv",
    [
        ["ask", "{data}", "total?", "--json"],
        ["chat", "{data}"],
        ["forge", "{data}", "total?", "--out", "{out}"],
        ["look", "{data}", "--ideas"],
        ["models"],
    ],
    ids=["ask", "chat", "forge", "look", "models"],
)
def test_a_config_mistake_is_one_line_not_a_traceback(
    tmp_path: Path, monkeypatch, argv: list[str]
) -> None:
    # FIXES X4: unknown keys are errors from 1.0.0, so every command must say so cleanly.
    config = tmp_path / "config.toml"
    config.write_text('colour = "blue"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))
    data = tmp_path / "sales.csv"
    data.write_text("region,revenue\nnorth,120\nsouth,80\n", encoding="utf-8")
    filled = [a.format(data=data, out=tmp_path / "out") for a in argv]

    result = runner.invoke(app, filled)

    said = " ".join(result.stderr.split())
    assert result.exit_code == 1
    assert "unknown key 'colour'" in said
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output


# --------------------------------------------------------------------------- #
# the --json schema
# --------------------------------------------------------------------------- #


def test_every_json_output_leads_with_its_schema_version(
    tmp_path: Path, monkeypatch, samples: dict[str, Path], stub_ollama
) -> None:
    # FIXES X4: a script reading --json can tell which shape it is getting.
    _laptop(monkeypatch)
    monkeypatch.setattr("insightsmith.cli.detect_installed_models", lambda: [])
    look = runner.invoke(app, ["look", str(samples["csv"]), "--json"])
    doctor = runner.invoke(app, ["doctor", "--json"])
    stub_ollama({"capabilities": ["completion"], "model_info": {"q.context_length": 8192}})
    config = tmp_path / "config.toml"
    config.write_text('[roles]\ncoder = "ollama/test"\n', encoding="utf-8")
    monkeypatch.setenv("INSIGHTSMITH_CONFIG", str(config))
    models = runner.invoke(app, ["models", "--json"])
    client = _stub_coder(monkeypatch, "result = float(df['revenue'].sum())")
    data = _ask_fixture(tmp_path, monkeypatch)
    ask = runner.invoke(app, ["ask", str(data), "total?", "--json"])
    client.close()

    for name, result in {"look": look, "doctor": doctor, "models": models, "ask": ask}.items():
        assert result.exit_code == 0, (name, result.output)
        payload = json.loads(result.stdout)
        assert next(iter(payload)) == "schema_version", name
        assert payload["schema_version"] == 1, name
