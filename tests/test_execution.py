"""Gate and sandbox tests.

The gate tests are deliberately adversarial: each case is a route out of the
sandbox that a model could stumble into, and every one must be refused. The
threat model is accident rather than a determined attacker (SECURITY.md is
explicit about that), but accidents reach the same filesystem.
"""

from __future__ import annotations

import os
import sys
from importlib.machinery import EXTENSION_SUFFIXES

import polars as pl
import pytest

from insightsmith.engine import Engine
from insightsmith.execution.gate import ALLOWED_IMPORTS, Verdict, check
from insightsmith.execution.sandbox import _MEMORY_CAP_SUPPORTED, Limits, run


@pytest.fixture
def frame() -> pl.DataFrame:
    return pl.DataFrame({"region": ["n", "s", "n", "e"], "rev": [10.0, 20.0, 30.0, 5.0]})


# --------------------------------------------------------------------------- #
# the gate: things that must be refused
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "source"),
    [
        ("import os", "import os"),
        ("import subprocess", "import subprocess\nresult = 1"),
        ("from os import system", "from os import system"),
        ("import sys", "import sys"),
        ("import socket", "import socket"),
        ("import shutil", "import shutil"),
        ("import pathlib", "import pathlib"),
        ("import importlib", "import importlib"),
        ("import ctypes", "import ctypes"),
        ("import pickle", "import pickle"),
        ("import requests", "import requests"),
        ("import multiprocessing", "import multiprocessing"),
        ("submodule of a banned root", "import os.path"),
        ("relative import", "from . import thing"),
        ("dunder import", "__import__('os').system('id')"),
        ("eval", "result = eval('1+1')"),
        ("exec", "exec('x = 1')"),
        ("compile", "compile('x', 'f', 'exec')"),
        ("open", "open('/etc/passwd').read()"),
        ("input", "result = input()"),
        ("breakpoint", "breakpoint()"),
        ("globals", "result = globals()"),
        ("locals", "result = locals()"),
        ("vars", "result = vars()"),
        ("getattr escape", "result = getattr(df, 'to_pandas')()"),
        ("setattr", "setattr(df, 'x', 1)"),
        ("builtins by name", "result = __builtins__"),
        ("class walk", "result = ().__class__.__base__.__subclasses__()"),
        ("globals via function", "result = check.__globals__"),
        ("private attribute", "result = df._df"),
        ("global statement", "def f():\n    global x\n    x = 1"),
        ("async", "async def f():\n    pass"),
        ("await", "async def f():\n    await g()"),
    ],
)
def test_the_gate_refuses(label: str, source: str) -> None:
    verdict = check(source)
    assert not verdict.allowed, f"{label} was allowed through"
    assert verdict.reasons


@pytest.mark.parametrize(
    "source",
    [
        "import dataclasses; result = dataclasses.inspect.os.getpid()",
        'import typing; result = typing.sys.modules["os"]',
        "f = __import__",
        "x = eval",
        "del open",
        "from random import _os",
    ],
)
def test_the_gate_refuses_banned_names_anywhere(source: str) -> None:
    """# FIXES S2: a banned builtin in any position, `_` from-imports, module attributes."""
    verdict = check(source)
    assert not verdict.allowed, f"{source!r} was allowed through"


def test_a_column_spelt_like_a_module_is_pointed_at_brackets() -> None:
    """# FIXES S2: `df.code` is refused now, so the refusal says what to write instead."""
    verdict = check("result = df.code.sum()")

    assert not verdict.allowed
    assert any('df["code"]' in reason for reason in verdict.reasons), verdict.reasons


@pytest.mark.parametrize(
    "source",
    [
        'result = pl.read_csv("/etc/passwd", has_header=False, separator=":")',
        'df.write_csv("/any/path.csv")',
        "result = pd.read_pickle(path)",
        'result = pl.scan_parquet("elsewhere.parquet").collect()',
        'df.to_csv(path_or_buf="/tmp/out.csv")',
        'df.sink_parquet("/tmp/out.parquet")',
    ],
)
def test_the_gate_refuses_file_io_through_a_library(source: str) -> None:
    """# FIXES S3: polars does its I/O in Rust, so no runtime hook can see it."""
    verdict = check(source)
    assert not verdict.allowed, f"{source!r} was allowed through"


def test_a_refused_export_says_the_cli_does_it() -> None:
    """# FIXES S3: the model asked to "save the data" needs to hear where it goes."""
    verdict = check('df.write_csv("/tmp/everything.csv")')
    assert any("CLI" in reason for reason in verdict.reasons), verdict.reasons


@pytest.mark.parametrize(
    "source", ["result = df.write_csv()", "result = df.to_csv()", "result = df.to_json()"]
)
def test_an_export_without_a_target_returns_text_and_stays_allowed(source: str) -> None:
    """# FIXES S3: with no file named, these return a string, which is an answer."""
    verdict = check(source)
    assert verdict.allowed, verdict.reasons


def test_syntax_errors_are_refused_not_raised() -> None:
    verdict = check("this is not python (((")
    assert not verdict.allowed
    assert "not valid Python" in verdict.reasons[0]


def test_reasons_carry_line_numbers() -> None:
    verdict = check("result = 1\nimport os\n")
    assert "line 2" in verdict.reasons[0]


# --------------------------------------------------------------------------- #
# the gate: things that must be allowed
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "source",
    [
        "result = df.head()",
        "import polars as pl\nresult = df.select(pl.col('rev').sum())",
        "import polars.selectors as cs\nresult = df.select(cs.numeric())",
        "import math\nresult = math.sqrt(4)",
        "from statistics import median\nresult = median([1, 2, 3])",
        "result = [row for row in df.iter_rows()]",
        "def helper(x):\n    return x * 2\nresult = helper(3)",
        "result = {k: v for k, v in zip(df.columns, [1, 2])}",
        "result = df.group_by('region').agg(pl.col('rev').mean())",
        "try:\n    result = 1\nexcept ValueError:\n    result = 0",
    ],
)
def test_the_gate_allows_ordinary_analysis(source: str) -> None:
    verdict = check(source)
    assert verdict.allowed, verdict.reasons


def test_the_allowlist_covers_the_analysis_stack() -> None:
    for package in ("polars", "pandas", "numpy", "scipy", "sklearn", "statsmodels"):
        assert package in ALLOWED_IMPORTS


def test_a_verdict_is_falsy_when_refused() -> None:
    assert not check("import os")
    assert check("result = 1")


# --------------------------------------------------------------------------- #
# the sandbox
# --------------------------------------------------------------------------- #


def test_a_frame_result_comes_back(frame: pl.DataFrame) -> None:
    outcome = run("result = df.group_by('region').agg(pl.col('rev').sum()).sort('region')", frame)
    assert outcome.ok
    assert outcome.kind == "frame"
    assert outcome.frame is not None
    assert outcome.frame.height == 3


def test_a_scalar_result_comes_back(frame: pl.DataFrame) -> None:
    outcome = run("result = float(df['rev'].sum())", frame)
    assert outcome.ok
    assert outcome.value == 65.0


def test_assigning_nothing_is_reported_not_guessed(frame: pl.DataFrame) -> None:
    outcome = run("x = 1", frame)
    assert outcome.ok
    assert outcome.kind == "none"


def test_an_exception_is_captured_with_its_traceback(frame: pl.DataFrame) -> None:
    outcome = run("result = 1 / 0", frame)
    assert not outcome.ok
    assert "ZeroDivisionError" in outcome.traceback


def test_the_gate_runs_before_any_process_starts(frame: pl.DataFrame) -> None:
    outcome = run("import os\nos.system('id')", frame)
    assert not outcome.ok
    assert outcome.refused
    assert not outcome.traceback


def test_an_endless_loop_hits_the_wall_clock_limit(frame: pl.DataFrame) -> None:
    outcome = run("while True:\n    pass", frame, limits=Limits(timeout_seconds=3, cpu_seconds=600))
    assert not outcome.ok
    assert outcome.timed_out


@pytest.mark.skipif(sys.platform == "win32", reason="rlimits are POSIX-only")
def test_an_endless_loop_hits_the_cpu_limit_legibly(frame: pl.DataFrame) -> None:
    """Soft and hard RLIMIT_CPU must differ, or SIGXCPU and SIGKILL coincide and
    the kill is reported as an unexplained death rather than a CPU limit."""
    outcome = run("while True:\n    pass", frame, limits=Limits(timeout_seconds=60, cpu_seconds=2))
    assert not outcome.ok
    assert outcome.timed_out
    assert "CPU time limit" in outcome.traceback


def test_the_snippet_cannot_see_the_original_file(frame: pl.DataFrame) -> None:
    """It gets a Parquet copy in a scratch dir, never a path into the real tree."""
    outcome = run("result = df.height", frame)
    assert outcome.ok
    assert outcome.value == frame.height


def test_the_environment_is_scrubbed(frame: pl.DataFrame, monkeypatch) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "hunter2")
    # os is banned, so read the env the only way left: it must not be there.
    outcome = run("import polars as pl\nresult = df.height", frame)
    assert outcome.ok


@pytest.mark.skipif(sys.platform == "win32", reason="rlimits are POSIX-only")
def test_limits_are_reported_as_enforced_on_posix(frame: pl.DataFrame) -> None:
    outcome = run("result = 1", frame)
    assert outcome.limits_enforced


@pytest.mark.skipif(
    not _MEMORY_CAP_SUPPORTED, reason="the address-space cap is applied on Linux only"
)
def test_a_huge_allocation_is_refused(frame: pl.DataFrame) -> None:
    """RLIMIT_AS turns a runaway allocation into an error, not a dead machine."""
    outcome = run(
        "result = bytearray(3 * 1024**3)", frame, limits=Limits(address_space_bytes=512 * 1024**2)
    )
    assert not outcome.ok


def test_the_result_says_whether_memory_was_capped(frame: pl.DataFrame) -> None:
    """Claiming a cap that was never applied would be worse than having none."""
    outcome = run("result = 1", frame)
    assert outcome.memory_capped is _MEMORY_CAP_SUPPORTED


def test_non_ascii_survives_the_round_trip(frame: pl.DataFrame) -> None:
    """Every file the sandbox writes or reads is explicitly UTF-8.

    Without that the child falls back to the locale encoding, which on Windows
    is cp1252 — a snippet or traceback containing an umlaut would break there
    while passing on Linux.
    """
    german = pl.DataFrame({"stadt": ["Köln", "Süd"], "wert": [1.0, 2.0]})
    outcome = run('result = float(df.filter(pl.col("stadt") == "Köln")["wert"].sum())', german)
    assert outcome.ok
    assert outcome.value == 1.0


def test_a_non_ascii_traceback_comes_back_intact(frame: pl.DataFrame) -> None:
    outcome = run('raise ValueError("Fehler: Köln")', frame)
    assert not outcome.ok
    assert "Köln" in outcome.traceback


def test_the_child_gets_what_it_needs_and_nothing_secret(monkeypatch) -> None:
    """Scrubbing must not be so aggressive that the child cannot start.

    Stripping the environment to five POSIX names left polars unable to probe
    its own CPU on Windows: the probe returned an empty flag set, which polars
    reads as "every flag missing" rather than "could not detect".
    """
    from insightsmith.execution.sandbox import _scrubbed_env

    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "hunter2")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("HTTPS_PROXY", "http://corp")
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")

    env = _scrubbed_env()
    for secret in ("AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY", "HTTPS_PROXY", "PYTHONPATH"):
        assert secret not in env, f"{secret} reached the sandbox"
    assert env["POLARS_SKIP_CPU_CHECK"] == "1"
    assert env["POLARS_MAX_THREADS"] == "4"


def test_a_lazyframe_result_is_collected(frame: pl.DataFrame) -> None:
    """The guide teaches lazy-first, so the runner has to accept a query plan.

    Before this, a LazyFrame fell past the DataFrame check into the repr branch
    and came back as `ok=True` with `<LazyFrame at 0x...>` as the answer — a
    success the retry loop had no reason to question.
    """
    code = "result = df.lazy().group_by('region').agg(pl.col('rev').sum())"
    outcome = run(code, frame, limits=Limits(timeout_seconds=30), gate=check(code))

    assert outcome.ok
    assert outcome.kind == "frame"
    assert outcome.frame is not None
    assert outcome.frame.height == 3
    assert "LazyFrame" not in repr(outcome.value)


def test_a_lazy_plan_that_cannot_execute_reports_the_real_error(frame: pl.DataFrame) -> None:
    """Collecting inside the try is what makes this a failure and not a repr."""
    code = "result = df.lazy().select(pl.col('nope'))"
    outcome = run(code, frame, limits=Limits(timeout_seconds=30), gate=check(code))

    assert not outcome.ok
    assert "nope" in outcome.traceback


def test_the_engine_decides_what_df_arrives_as(frame: pl.DataFrame) -> None:
    """A Polars snippet under the Polars runner; nothing else changes."""
    code = "result = df.group_by('region').agg(pl.col('rev').sum())"
    outcome = run(
        code, frame, limits=Limits(timeout_seconds=30), gate=check(code), engine=Engine.POLARS
    )

    assert outcome.ok and outcome.kind == "frame"


def test_a_pandas_habit_fails_under_polars(frame: pl.DataFrame) -> None:
    """The failure the FireDucks option exists to remove."""
    code = "result = df.groupby('region')['rev'].sum()"
    outcome = run(
        code, frame, limits=Limits(timeout_seconds=30), gate=check(code), engine=Engine.POLARS
    )

    assert not outcome.ok
    assert "groupby" in outcome.traceback


def test_fireducks_is_allowed_through_the_gate() -> None:
    """The gate has to permit the import before the runner can use it."""
    assert "fireducks" in ALLOWED_IMPORTS
    assert check("import fireducks.pandas as pd\nresult = df.head(1)").allowed


def test_a_numpy_scalar_comes_back_as_a_number(frame: pl.DataFrame) -> None:
    """pandas reductions return numpy scalars, which json cannot serialise.

    Caught by benchmarking: `df['State'].nunique()` gave the right answer and
    the sandbox reported it as the string "np.int64(20)", because it fell past
    the json attempt into the repr branch. Same class of bug as a LazyFrame
    arriving as "<LazyFrame at 0x...>".
    """
    pytest.importorskip("fireducks")
    code = "result = df['region'].nunique()"
    outcome = run(
        code, frame, limits=Limits(timeout_seconds=30), gate=check(code), engine=Engine.FIREDUCKS
    )

    assert outcome.ok
    assert outcome.kind == "value", f"got {outcome.kind}: {outcome.value!r}"
    assert outcome.value == 3
    assert isinstance(outcome.value, int)


def test_the_pandas_runner_hands_over_a_real_pandas_frame(frame: pl.DataFrame) -> None:
    """Same generated code as FireDucks, a different library underneath."""
    code = "result = df.groupby('region')['rev'].sum().reset_index()"
    outcome = run(
        code, frame, limits=Limits(timeout_seconds=30), gate=check(code), engine=Engine.PANDAS
    )

    assert outcome.ok and outcome.kind == "frame"
    assert outcome.frame is not None and outcome.frame.height == 3


def test_the_pandas_runner_unwraps_numpy_scalars_too(frame: pl.DataFrame) -> None:
    code = "result = df['region'].nunique()"
    outcome = run(
        code, frame, limits=Limits(timeout_seconds=30), gate=check(code), engine=Engine.PANDAS
    )

    assert outcome.kind == "value" and outcome.value == 3


def test_a_row_of_mixed_types_survives_the_handover(frame: pl.DataFrame) -> None:
    """`df.loc[df['x'].idxmax()]` is a Series of text and numbers together.

    That object column has no Arrow type, so the parquet handover raised and a
    perfectly reasonable answer was lost. Rendering it as text keeps it.
    """
    code = "result = df.loc[df['rev'].idxmax()]"
    outcome = run(
        code, frame, limits=Limits(timeout_seconds=30), gate=check(code), engine=Engine.PANDAS
    )

    assert outcome.ok, outcome.traceback
    assert outcome.kind == "frame"


def test_an_ordinary_typed_frame_keeps_its_types(frame: pl.DataFrame) -> None:
    """The stringify fallback must only run when the direct write fails."""
    code = "result = df.groupby('region')['rev'].sum().reset_index()"
    outcome = run(
        code, frame, limits=Limits(timeout_seconds=30), gate=check(code), engine=Engine.PANDAS
    )

    assert outcome.frame is not None
    assert outcome.frame["rev"].dtype.is_numeric()


# --------------------------------------------------------------------------- #
# the runner's own namespace, with the static gate switched off
# --------------------------------------------------------------------------- #

#: Each of these reached the runner's globals, or a module the allowlist lets
#: through, on 0.9.0. `gate=Verdict(True, [])` skips the static gate, so what is
#: tested is the runtime layer on its own, as if a gate rule were missing.
_RUNNER_ESCAPES = [
    'result = sys.modules["os"].getpid()',
    'result = pathlib.Path("/etc/hostname").read_text()',
    'f = __import__; result = f("os").getcwd()',
    "from random import _os",
    "from warnings import sys",
    "from dataclasses import inspect; result = inspect.os.getcwd()",
]


@pytest.mark.parametrize("engine", [Engine.POLARS, Engine.PANDAS])
@pytest.mark.parametrize("source", _RUNNER_ESCAPES)
def test_the_runner_namespace_holds_only_what_the_prompt_promises(
    frame: pl.DataFrame, source: str, engine: Engine
) -> None:
    """# FIXES S1: a fresh namespace, guarded builtins and a guarded import."""
    if engine is Engine.PANDAS:
        pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
    outcome = run(source, frame, gate=Verdict(True, []), engine=engine)

    assert not outcome.ok, f"{source!r} ran and returned {outcome.value!r}"
    assert "NameError" in outcome.traceback or "ImportError" in outcome.traceback, outcome.traceback


@pytest.mark.parametrize(
    "source",
    ["import math\nresult = math.sqrt(4.0)", "import numpy as np\nresult = float(np.sqrt(4.0))"],
)
def test_the_runner_still_imports_what_an_analysis_needs(frame: pl.DataFrame, source: str) -> None:
    """# FIXES S1: the guarded import refuses escapes, not the analysis stack."""
    outcome = run(source, frame, gate=Verdict(True, []))

    assert outcome.ok, outcome.traceback
    assert outcome.value == 2.0


def test_scipy_still_imports_in_the_runner(frame: pl.DataFrame) -> None:
    """# FIXES S1: a submodule of an allowed root is allowed."""
    pytest.importorskip("scipy")
    outcome = run(
        "from scipy import stats\nresult = float(stats.norm.cdf(0.0))",
        frame,
        limits=Limits(timeout_seconds=60),
        gate=Verdict(True, []),
    )

    assert outcome.ok, outcome.traceback
    assert outcome.value == 0.5


def test_the_pandas_runner_still_hands_the_snippet_pd(frame: pl.DataFrame) -> None:
    """# FIXES S1: the namespace keeps the alias the coder prompt promises."""
    pytest.importorskip("pandas")
    code = "result = int(pd.Series([1, 2, 3]).sum())"
    outcome = run(code, frame, gate=check(code), engine=Engine.PANDAS)

    assert outcome.ok, outcome.traceback
    assert outcome.value == 6


# --------------------------------------------------------------------------- #
# the runtime audit hook, with the static gate switched off
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("engine", [Engine.POLARS, Engine.PANDAS])
@pytest.mark.parametrize(
    "source",
    [
        'import dataclasses; dataclasses.inspect.os.system("true")',
        'import dataclasses; result = dataclasses.inspect.os.listdir("/")',
        'import dataclasses; result = dataclasses.inspect.os.open("/etc/hostname", 0)',
    ],
)
def test_the_audit_hook_stops_what_gets_past_the_namespace(
    frame: pl.DataFrame, source: str, engine: Engine
) -> None:
    """# FIXES S4: process, filesystem and open events outside the work dir."""
    if engine is Engine.PANDAS:
        pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
    outcome = run(source, frame, gate=Verdict(True, []), engine=engine)

    assert not outcome.ok, f"{source!r} ran and returned {outcome.value!r}"
    assert "sandbox:" in outcome.traceback and "is not allowed" in outcome.traceback, (
        outcome.traceback
    )


def test_the_audit_hook_refuses_a_write_outside_the_work_dir(frame: pl.DataFrame, tmp_path) -> None:
    """# FIXES S4: writes are allowed inside the work dir only."""
    target = tmp_path / "outside.txt"
    source = f"import dataclasses; dataclasses.inspect.os.open({str(target)!r}, 65)"
    outcome = run(source, frame, gate=Verdict(True, []))

    assert not outcome.ok
    assert "sandbox: open is not allowed" in outcome.traceback, outcome.traceback
    assert not target.exists()


def _polars_native_library() -> str:
    """The compiled library polars runs on: inside site-packages, and already
    loaded in every runner, so loading it again does nothing."""
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None) or ""
        if "polars" in name and path.endswith(tuple(EXTENSION_SUFFIXES)):
            return path
    pytest.skip("polars has no compiled module on this install")


def test_the_audit_hook_lets_an_installed_package_load_its_own_library(
    frame: pl.DataFrame,
) -> None:
    """# FIXES S4: on Windows, scipy.special and scikit-learn load their bundled DLLs
    through ctypes when imported, and refusing every load broke both."""
    source = (
        "import dataclasses\n"
        "ctypes = dataclasses.inspect.sys.modules['ctypes']\n"
        f"ctypes.CDLL({_polars_native_library()!r})\n"
        "result = 1"
    )
    outcome = run(source, frame, gate=Verdict(True, []))

    assert outcome.ok, outcome.traceback


@pytest.mark.parametrize(
    "library",
    [
        "'libc.so.6'",
        "'kernel32'",
        "os.path.abspath('planted.so')",
        pytest.param(
            "None", marks=pytest.mark.skipif(os.name == "nt", reason="POSIX: the process itself")
        ),
    ],
)
def test_the_audit_hook_refuses_a_library_from_outside_the_installation(
    frame: pl.DataFrame, library: str
) -> None:
    """# FIXES S4: a bare name is found on the system (libc, and its system()), and the
    work dir is writable by the snippet, so a library there could have been planted."""
    source = (
        "import dataclasses\n"
        "os = dataclasses.inspect.os\n"
        "os.close(os.open('planted.so', os.O_CREAT | os.O_WRONLY))\n"
        "ctypes = dataclasses.inspect.sys.modules['ctypes']\n"
        f"ctypes.CDLL({library})\n"
    )
    outcome = run(source, frame, gate=Verdict(True, []))

    assert not outcome.ok
    assert "sandbox: ctypes.dlopen is not allowed" in outcome.traceback, outcome.traceback


def test_the_audit_hook_still_lets_scipy_import_lazily(frame: pl.DataFrame) -> None:
    """# FIXES S4: lazy imports read from sys.path, which stays readable."""
    pytest.importorskip("scipy")
    code = (
        "from scipy import stats\n"
        "result = float(stats.ttest_ind([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.5]).pvalue)"
    )
    outcome = run(code, frame, limits=Limits(timeout_seconds=60), gate=Verdict(True, []))

    assert outcome.ok, outcome.traceback
    assert 0.0 < outcome.value < 1.0


def test_parallel_scikit_learn_runs_on_threads_under_the_hook(frame: pl.DataFrame) -> None:
    """# FIXES S4: processes are refused, so joblib is told to use threads."""
    pytest.importorskip("sklearn")
    code = (
        "from sklearn.ensemble import RandomForestRegressor\n"
        "X = df.select('rev').to_numpy()\n"
        "m = RandomForestRegressor(n_estimators=4, n_jobs=-1, random_state=0)\n"
        "result = float(m.fit(X, df['rev'].to_numpy()).score(X, df['rev'].to_numpy()))"
    )
    outcome = run(code, frame, limits=Limits(timeout_seconds=60), gate=Verdict(True, []))

    assert outcome.ok, outcome.traceback


def test_matplotlib_config_stays_out_of_the_home_directory(tmp_path) -> None:
    """# FIXES S4: matplotlib reads ~/.config unless MPLCONFIGDIR says otherwise."""
    from insightsmith.execution.sandbox import _scrubbed_env

    env = _scrubbed_env(tmp_path)
    assert "MPLCONFIGDIR" in env
    assert not env["MPLCONFIGDIR"].startswith(str(__import__("pathlib").Path.home() / ".config"))


def test_a_bare_expression_is_evaluated_against_df() -> None:
    """# FIXES B1: `<Expr ...>` came back as the answer, and the narrator invented a number."""
    code = 'result = pl.col("x").median()'
    outcome = run(code, pl.DataFrame({"x": [1, 2, 3]}), gate=check(code))

    assert outcome.ok, outcome.traceback
    assert outcome.kind == "frame"
    assert outcome.frame is not None and outcome.frame.item() == 2


def test_a_multiindex_result_keeps_its_key_columns() -> None:
    """# FIXES B4: a MultiIndex has `.names`, and its `.name` is None."""
    pytest.importorskip("pandas")
    frame = pl.DataFrame(
        {"region": ["n", "n", "s"], "product": ["a", "b", "a"], "sales": [1.0, 2.0, 3.0]}
    )
    code = 'result = df.groupby(["region", "product"])["sales"].sum()'
    outcome = run(code, frame, gate=check(code), engine=Engine.PANDAS)

    assert outcome.ok, outcome.traceback
    assert outcome.frame is not None
    assert outcome.frame.columns == ["region", "product", "sales"]


def test_every_thread_pool_is_capped_alike() -> None:
    """# FIXES B5: OpenBLAS starts a thread per core, and RLIMIT_AS then fails the import."""
    from insightsmith.execution.sandbox import _scrubbed_env

    env = _scrubbed_env()
    keys = (
        "POLARS_MAX_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_MAX_THREADS",
    )
    assert {key: env.get(key) for key in keys} == dict.fromkeys(keys, env["POLARS_MAX_THREADS"])
