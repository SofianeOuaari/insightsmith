"""OS-level isolation of the sandbox's child process: bubblewrap, Linux only.

The tests that need a working bubblewrap skip without one, except where
``INSIGHTSMITH_TEST_ISOLATION=1`` says it must work (CI's Linux jobs), so a
broken sandbox fails there rather than quietly skipping.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
from itertools import pairwise
from pathlib import Path

import polars as pl
import pytest

from insightsmith.config import load_config
from insightsmith.errors import ConfigError, IsolationError
from insightsmith.execution import isolation, sandbox
from insightsmith.execution.isolation import Isolation, bwrap_command, bwrap_for, returncode
from insightsmith.execution.sandbox import Limits, run

FRAME = pl.DataFrame({"region": ["north", "south", "north"], "rev": [10.0, 20.0, 35.0]})
NOT_INSTALLED = "bubblewrap (bwrap) is not installed"


@pytest.fixture
def bwrap() -> str:
    """The bubblewrap binary, when it can really isolate on this machine."""
    binary, reason = isolation._probe()
    if binary is None:
        if os.environ.get("INSIGHTSMITH_TEST_ISOLATION") == "1":
            pytest.fail(f"isolation must work here: {reason}")
        pytest.skip(reason or "no isolation")
    return binary


@pytest.fixture
def unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(isolation, "_probe", lambda: (None, NOT_INSTALLED))


# --------------------------------------------------------------------------- #
# the wall itself, with every filter out of the way
# --------------------------------------------------------------------------- #

#: Plain Python, run under bubblewrap directly: no gate, no runner namespace, no
#: audit hook. Whatever it is refused here, the OS refused.
_PROBE = textwrap.dedent(
    """
    import json, socket, sys
    secret, outside, planted, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    out = {}
    for name, path in (("hostname", "/etc/hostname"), ("private", secret)):
        try:
            open(path).read()
            out[name] = "read"
        except OSError:
            out[name] = "blocked"
    for name, path in (("outside", outside), ("planted", planted)):
        try:
            open(path, "w").write("x")
            out[name] = "wrote"
        except OSError:
            out[name] = "blocked"
    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        out["socket"] = "connected"
    except OSError:
        out["socket"] = "blocked"
    open("inside.txt", "w").write("ok")
    out["work"] = "wrote"
    print(json.dumps(out))
    """
)


def test_isolated_code_cannot_read_write_outside_or_open_a_socket(
    bwrap: str, tmp_path: Path
) -> None:
    # FIXES X1
    work = tmp_path / "work"
    work.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("not for the snippet", encoding="utf-8")
    # Next to the work dir. It may land in the sandbox's private /tmp, which is
    # thrown away; what must never happen is that it reaches this filesystem.
    outside = tmp_path / "escaped.txt"
    # Inside the Python installation, bound read-only: refused outright, or a
    # snippet could plant code that every later run would import.
    planted = Path(sys.prefix) / "insightsmith-test-planted.py"
    argv = [sys.executable, "-I", "-c", _PROBE, str(secret), str(outside), str(planted)]
    try:
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                bwrap_command(bwrap, work, [*argv, str(server.getsockname()[1])]),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
                env={"PATH": os.environ.get("PATH", "/usr/bin")},
            )
        planted_on_host = planted.exists()
    finally:
        planted.unlink(missing_ok=True)

    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    assert seen["hostname"] == "blocked"
    assert seen["private"] == "blocked"
    assert seen["planted"] == "blocked"
    assert seen["socket"] == "blocked"
    assert seen["work"] == "wrote"
    assert not outside.exists()
    assert not planted_on_host
    assert (work / "inside.txt").read_text(encoding="utf-8") == "ok"


def test_an_isolated_snippet_still_answers(bwrap: str) -> None:
    # FIXES X1
    outcome = run(
        "result = df.group_by('region').agg(pl.col('rev').sum()).sort('region')",
        FRAME,
        isolation=Isolation.REQUIRED,
    )
    assert outcome.ok, outcome.traceback
    assert outcome.isolated
    assert outcome.frame is not None
    assert outcome.frame["rev"].to_list() == [45.0, 20.0]


def test_the_analysis_stack_imports_under_isolation(bwrap: str) -> None:
    # FIXES X1
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    source = (
        "import numpy as np\n"
        "from scipy import stats\n"
        "from sklearn.linear_model import LinearRegression\n"
        "x = np.array([[1.0], [2.0], [3.0]])\n"
        "fit = LinearRegression().fit(x, np.array([2.0, 4.0, 6.0]))\n"
        "r = stats.pearsonr([1, 2, 3], [2, 4, 7])[0]\n"
        "result = [round(float(fit.coef_[0]), 6), round(float(r), 3)]"
    )
    outcome = run(source, FRAME, isolation=Isolation.REQUIRED)
    assert outcome.ok, outcome.traceback
    assert outcome.isolated
    assert outcome.value == [2.0, 0.993]


def test_the_cpu_limit_is_still_named_under_isolation(bwrap: str) -> None:
    # FIXES X1
    outcome = run(
        "while True:\n    pass",
        FRAME,
        limits=Limits(timeout_seconds=60, cpu_seconds=2),
        isolation=Isolation.REQUIRED,
    )
    assert not outcome.ok
    assert outcome.timed_out
    assert "CPU time limit" in outcome.traceback


def test_the_wall_clock_limit_still_holds_under_isolation(bwrap: str) -> None:
    # FIXES X1
    outcome = run(
        "while True:\n    pass",
        FRAME,
        limits=Limits(timeout_seconds=3, cpu_seconds=600),
        isolation=Isolation.REQUIRED,
    )
    assert not outcome.ok
    assert outcome.timed_out


# --------------------------------------------------------------------------- #
# the command
# --------------------------------------------------------------------------- #


def test_the_command_unshares_everything_and_writes_only_to_the_work_dir(tmp_path: Path) -> None:
    # FIXES X1
    argv = bwrap_command("/usr/bin/bwrap", tmp_path, ["python", "-I", "runner.py"])
    work = str(tmp_path)

    assert argv[0] == "/usr/bin/bwrap"
    assert argv[-4:] == ["--", "python", "-I", "runner.py"]
    for flag in ("--unshare-all", "--die-with-parent", "--new-session"):
        assert flag in argv
    assert "--share-net" not in argv
    pairs = list(zip(argv, argv[1:], argv[2:], strict=False))
    writable = [(src, dst) for flag, src, dst in pairs if flag == "--bind"]
    assert writable == [(work, work)], "the work dir is the only writable bind"
    assert ("--remount-ro", "/") in list(pairwise(argv))
    assert argv.index("--tmpfs") < argv.index("--bind"), "the tmpfs goes in before the work dir"
    home = str(Path.home().resolve())
    bound = [src for flag, src, _ in pairs if flag in ("--bind", "--ro-bind", "--ro-bind-try")]
    assert home not in bound
    assert "/etc" not in bound


def test_the_python_installation_is_bound_read_only(tmp_path: Path) -> None:
    # FIXES X1
    argv = bwrap_command("bwrap", tmp_path, ["python"])
    read_only = [src for flag, src in pairwise(argv) if flag == "--ro-bind"]
    prefix = str(Path(sys.prefix).resolve())
    assert any(
        prefix == root or prefix.startswith(root.rstrip(os.sep) + os.sep) for root in read_only
    )


def test_a_python_installed_in_the_home_directory_is_not_called_isolated(tmp_path: Path) -> None:
    # FIXES X1
    home = str(Path.home().resolve())
    assert isolation._too_broad([home]) == home
    assert isolation._too_broad([str(Path(home).parent)]) == str(Path(home).parent)
    assert isolation._too_broad([str(tmp_path)]) is None


@pytest.mark.parametrize(("code", "child"), [(152, -24), (137, -9), (1, 1), (0, 0), (128, 128)])
def test_bubblewraps_signal_exit_codes_read_as_signals(code: int, child: int) -> None:
    # FIXES X1
    assert returncode(code) == child


# --------------------------------------------------------------------------- #
# when it is used
# --------------------------------------------------------------------------- #


def test_auto_runs_without_isolation_where_there_is_none(unavailable: None) -> None:
    # FIXES X1
    outcome = run("result = float(df['rev'].sum())", FRAME, isolation=Isolation.AUTO)
    assert outcome.ok
    assert outcome.value == 65.0
    assert not outcome.isolated


def test_required_refuses_before_anything_runs(
    unavailable: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # FIXES X1
    spawned: list[object] = []
    monkeypatch.setattr(sandbox, "_spawn", lambda *a, **k: spawned.append(a))

    with pytest.raises(IsolationError) as caught:
        run("result = 1", FRAME, isolation=Isolation.REQUIRED)

    assert NOT_INSTALLED in str(caught.value)
    assert '"required"' in str(caught.value)
    assert spawned == []


def test_off_never_isolates_even_where_it_could(monkeypatch: pytest.MonkeyPatch) -> None:
    # FIXES X1
    monkeypatch.setattr(isolation, "_probe", lambda: ("/nonexistent/bwrap", None))
    assert bwrap_for(Isolation.OFF) is None
    outcome = run("result = 1", FRAME, isolation=Isolation.OFF)
    assert outcome.ok
    assert not outcome.isolated


def test_a_refused_snippet_is_refused_whatever_the_isolation(unavailable: None) -> None:
    # FIXES X1
    outcome = run("import os", FRAME, isolation=Isolation.REQUIRED)
    assert outcome.refused
    assert not outcome.isolated


# --------------------------------------------------------------------------- #
# why it is not used
# --------------------------------------------------------------------------- #


def test_outside_linux_the_reason_says_linux_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # FIXES X1
    monkeypatch.setattr(sys, "platform", "darwin")
    binary, reason = isolation._detect()
    assert binary is None
    assert reason == "OS isolation is available only on Linux"
    assert "Install bubblewrap" not in isolation.required_message(reason)


def test_without_bubblewrap_the_reason_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    # FIXES X1
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(isolation.shutil, "which", lambda name: None)
    assert isolation._detect() == (None, NOT_INSTALLED)
    assert "Install bubblewrap" in isolation.required_message(NOT_INSTALLED)


def test_a_bubblewrap_that_cannot_start_is_not_trusted(monkeypatch: pytest.MonkeyPatch) -> None:
    # FIXES X1
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(isolation.shutil, "which", lambda name: "/usr/bin/bwrap")
    monkeypatch.setattr(isolation, "_python_roots", lambda: ["/opt/python"])
    failure = subprocess.CompletedProcess(
        [], 1, "", "bwrap: No permissions to create a new namespace\n"
    )
    monkeypatch.setattr(isolation.subprocess, "run", lambda *a, **k: failure)

    binary, reason = isolation._detect()

    assert binary is None
    assert reason is not None
    assert "cannot start a sandbox here" in reason
    assert "No permissions to create a new namespace" in reason


def test_a_working_bubblewrap_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    # FIXES X1
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(isolation.shutil, "which", lambda name: "/usr/bin/bwrap")
    monkeypatch.setattr(isolation, "_python_roots", lambda: ["/opt/python"])
    monkeypatch.setattr(
        isolation.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, "", "")
    )
    assert isolation._detect() == ("/usr/bin/bwrap", None)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #


def test_isolation_defaults_to_auto(tmp_path: Path) -> None:
    # FIXES X1
    assert load_config(tmp_path / "absent.toml").sandbox.isolation is Isolation.AUTO


@pytest.mark.parametrize("mode", ["auto", "required", "off"])
def test_isolation_is_read_from_the_sandbox_table(tmp_path: Path, mode: str) -> None:
    # FIXES X1
    path = tmp_path / "config.toml"
    path.write_text(f'[sandbox]\nisolation = "{mode}"\n', encoding="utf-8")
    assert load_config(path).sandbox.isolation is Isolation(mode)


def test_an_unknown_isolation_is_refused_with_the_choices(tmp_path: Path) -> None:
    # FIXES X1
    path = tmp_path / "config.toml"
    path.write_text('[sandbox]\nisolation = "strict"\n', encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_config(path)
    assert "sandbox.isolation" in str(caught.value)
    assert "auto, required, off" in str(caught.value)


def test_a_bubblewrap_that_vanishes_mid_session_fails_the_run_not_the_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # FIXES X1
    monkeypatch.setattr(isolation, "_probe", lambda: ("/nonexistent/bwrap", None))
    outcome = run("result = 1", FRAME, isolation=Isolation.AUTO)
    assert not outcome.ok
    assert "could not start bubblewrap" in outcome.traceback
    assert outcome.isolated


def test_packages_chained_in_from_another_environment_are_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # FIXES X1: `uv run --with` and similar tools chain environments with .pth
    # files, and a package found there must still import under isolation.
    chained = tmp_path / "other-env" / "lib" / "python3.11" / "site-packages"
    chained.mkdir(parents=True)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(sys, "path", [str(project), *sys.path, str(chained)])

    argv = bwrap_command("bwrap", tmp_path / "work", ["python"])
    read_only = [src for flag, src in pairwise(argv) if flag == "--ro-bind"]

    assert str(chained.resolve()) in read_only
    assert str(project.resolve()) not in read_only, "a script's own folder is not a library"


@pytest.mark.skipif(sys.platform == "win32", reason="creating symlinks needs privileges")
def test_a_link_into_the_python_installation_is_bound_where_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # X1 follow-up: uv's managed Pythons sit behind a minor-version link
    # (cpython-3.13-... -> cpython-3.13.18-...), and a venv's python points
    # through it. Python 3.13.18 reports only the real folder, so the link was
    # never bound and bubblewrap could not find the interpreter (CI, 1.0.0).
    real = tmp_path / "cpython-3.13.18"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python3.13").touch()
    (real / "bin" / "python3").symlink_to("python3.13")
    minor = tmp_path / "cpython-3.13"
    minor.symlink_to(real)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(minor / "bin" / "python3")
    monkeypatch.setattr(sys, "executable", str(venv / "bin" / "python"))
    monkeypatch.setattr(sys, "_base_executable", str(minor / "bin" / "python3.13"))
    monkeypatch.setattr(isolation, "_python_roots", lambda: [str(venv), str(real)])

    argv = bwrap_command("bwrap", tmp_path / "work", ["python"])
    read_only = [src for flag, src in pairwise(argv) if flag == "--ro-bind"]

    assert str(minor) in read_only
    assert read_only.count(str(minor)) == 1
    assert argv.index(str(minor)) < argv.index("--bind"), "bound before the root is sealed"
    assert str(venv / "bin" / "python") not in read_only, "a bound folder already has its links"


@pytest.mark.skipif(sys.platform == "win32", reason="creating symlinks needs privileges")
def test_a_link_to_somewhere_unbound_is_never_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # X1 follow-up: some systems link /home to /var/home. Binding that link
    # would bring every home directory in; inside, it must stay a plain folder
    # holding only what is bound beneath it.
    var_home = tmp_path / "var" / "home" / "me"
    real = var_home / "python" / "cpython-3.13.18"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python3.13").touch()
    (var_home / "python" / "cpython-3.13").symlink_to(real)
    home = tmp_path / "home"
    home.symlink_to(tmp_path / "var" / "home")
    (var_home / "venv" / "bin").mkdir(parents=True)
    minor_via_home = home / "me" / "python" / "cpython-3.13"
    (var_home / "venv" / "bin" / "python").symlink_to(minor_via_home / "bin" / "python3.13")
    venv = home / "me" / "venv"
    monkeypatch.setattr(sys, "executable", str(venv / "bin" / "python"))
    monkeypatch.setattr(sys, "_base_executable", "")
    roots = [str(venv), str(var_home / "venv"), str(real)]
    monkeypatch.setattr(isolation, "_python_roots", lambda: roots)

    argv = bwrap_command("bwrap", tmp_path / "work", ["python"])
    read_only = [src for flag, src in pairwise(argv) if flag == "--ro-bind"]

    assert str(home) not in read_only
    assert str(minor_via_home) in read_only, "the path the venv names must resolve inside"


def test_python_reached_through_an_unbound_folder_link_still_starts(
    bwrap: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # X1 follow-up: the same situation, run for real. The link is to the whole
    # installation, as uv's is, so Python finds its library through it too.
    interpreter = Path(sys.executable).resolve()
    link = tmp_path / "minor-version"
    link.symlink_to(interpreter.parent.parent)
    via_link = str(link / interpreter.parent.name / interpreter.name)
    monkeypatch.setattr(sys, "executable", via_link)
    work = tmp_path / "work"
    work.mkdir()

    done = subprocess.run(  # noqa: S603 - fixed argv, no shell
        bwrap_command(bwrap, work, [via_link, "-I", "-c", "print('started')"]),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "started"
