"""Running generated code in a separate, constrained process.

Layers two, three and four of design doc §7. The snippet never runs in this
process: one ``while True`` in-process and the CLI is gone, and one bad
attribute access could reach the caller's own objects.

Two deliberate departures from §7, both load-bearing:

* **``-I`` without ``-S``.** ``-S`` skips ``site``, which removes
  ``site-packages`` and makes ``import polars`` fail — the snippet could not do
  its job. ``-I`` alone still discards ``PYTHONPATH``, ``PYTHON*`` variables and
  user site-packages, which is the injection route that matters.
* **Results come back as JSON or Parquet, never pickle.** §7 suggests a pickle
  file, but unpickling is arbitrary code execution *in the parent*, which would
  hand back everything the sandbox just took away.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import polars as pl

from insightsmith.engine import Engine
from insightsmith.execution.gate import ALLOWED_IMPORTS, BANNED_CALLS, Verdict, check
from insightsmith.execution.isolation import Isolation, bwrap_command, bwrap_for, returncode

__all__ = ["DEFAULT_LIMITS", "Limits", "SandboxResult", "run"]

#: Whether a virtual-address-space cap can be applied without breaking imports.
_MEMORY_CAP_SUPPORTED: Final = sys.platform.startswith("linux")

#: What every runner puts in front of the snippet: builtins without the ones the
#: gate refuses, and an ``import`` that applies the gate's allowlist at runtime.
#: The gate reads source text, and an alias (``f = __import__``) or a module that
#: carries ``os`` as a plain attribute (``from warnings import sys``) gets past a
#: reading. The allowlist is formatted in from gate.py, so it stays the one place
#: that says what may be imported.
_GUARD: Final = """\
import builtins as _builtins_module
import types as _types

_ALLOWED_IMPORTS = frozenset(@ALLOWED_IMPORTS@)
_real_import = _builtins_module.__import__


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("sandbox: relative imports are not allowed")
    if name.partition(".")[0] not in _ALLOWED_IMPORTS:
        raise ImportError(f"sandbox: import of {name!r} is not allowed")
    names = tuple(fromlist or ())
    for item in names:
        if str(item).startswith("_"):
            raise ImportError(f"sandbox: importing {item!r} from {name!r} is not allowed")
    module = _real_import(name, globals, locals, fromlist, level)
    if "*" in names:
        names = tuple(
            getattr(module, "__all__", None) or [n for n in vars(module) if not n.startswith("_")]
        )
    # An allowed module can hold a disallowed one as a plain attribute.
    for item in names:
        value = getattr(module, str(item), None)
        if isinstance(value, _types.ModuleType):
            if value.__name__.partition(".")[0] not in _ALLOWED_IMPORTS:
                raise ImportError(f"sandbox: {name}.{item} is not allowed")
    return module


_safe_builtins = {
    _key: _value
    for _key, _value in vars(_builtins_module).items()
    if _key not in frozenset(@BANNED_CALLS@)
}
_safe_builtins["__import__"] = _guarded_import


# The audit hook, installed right before the snippet runs and impossible to
# remove once it is. Defence in depth for whatever gets past the gate and the
# namespace at the Python level. Native code is invisible to it: polars does its
# file I/O in Rust and numpy in C, which is why the gate refuses library I/O by
# name. This layer stops accidents, not a determined attacker. Everything the
# hook consults is local to it, so nothing at module level can be edited to
# loosen it.
def _install_audit_hook(work):
    import os as _os
    import sys as _sys

    denied = frozenset(
        {
            # processes
            "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
            "subprocess.Popen", "pty.spawn",
            # network
            "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto",
            "socket.sendmsg", "http.client.connect", "urllib.Request",
            # native code (ctypes.dlopen is decided by path, below)
            "ctypes.dlsym", "ctypes.cdata",
        }
    )
    # Filesystem events, by the positions of their path arguments.
    filesystem = {
        "os.remove": (0,), "os.rename": (0, 1), "os.rmdir": (0,), "os.mkdir": (0,),
        "os.symlink": (0, 1), "os.link": (0, 1), "os.truncate": (0,), "os.chmod": (0,),
        "os.chown": (0,), "os.chdir": (0,), "os.listdir": (0,), "os.scandir": (0,),
        "shutil.rmtree": (0,), "shutil.copyfile": (0, 1), "shutil.move": (0, 1),
        "glob.glob": (0,),
    }
    # Listing a directory reads it. The import system lists package directories
    # on sys.path whenever a lazy import fills its cache (scipy does this all the
    # time), so listings follow the read rule and the rest the write rule.
    listings = frozenset({"os.listdir", "os.scandir", "glob.glob"})

    realpath, normcase = _os.path.realpath, _os.path.normcase
    fspath, fsdecode, sep = _os.fspath, _os.fsdecode, _os.sep
    write_flags = _os.O_WRONLY | _os.O_RDWR | _os.O_APPEND | _os.O_CREAT | _os.O_TRUNC

    def resolve(path):
        # normcase: Windows paths compare without regard to case.
        path = fspath(path)
        return normcase(realpath(fsdecode(path) if isinstance(path, bytes) else path))

    def roots(paths):
        return tuple({resolve(path).rstrip(sep) + sep for path in paths if path})

    # Lazy imports (scipy's, above all) read from sys.path after the hook is in.
    writable = roots([work])
    readable = roots([work, _sys.prefix, _sys.base_prefix, _sys.exec_prefix, *_sys.path])
    # Packages load their own native libraries through ctypes: on Windows,
    # scipy.special and scikit-learn do it when imported. A file inside the
    # Python installation is code the user installed. A bare name is looked up
    # on the system (libc, and its system()), and the work dir is the snippet's
    # to write, so neither is loaded.
    loadable = roots([_sys.prefix, _sys.base_prefix, _sys.exec_prefix, *_sys.path])

    def inside(path, allowed):
        if path is None:  # os.listdir() with no argument lists the work dir
            path = "."
        if isinstance(path, int):
            return False
        try:
            return (resolve(path) + sep).startswith(allowed)
        except (TypeError, ValueError):
            return False

    def hook(event, args):
        if event in denied:
            raise PermissionError(f"sandbox: {event} is not allowed")
        if event == "ctypes.dlopen":
            name = args[0] if args else None
            if name is None or not inside(name, loadable) or inside(name, writable):
                raise PermissionError(f"sandbox: {event} is not allowed")
            return
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            if isinstance(path, int):  # an already open descriptor
                return
            writes = isinstance(mode, str) and any(c in mode for c in "wax+")
            writes = writes or bool(isinstance(flags, int) and flags & write_flags)
            if not inside(path, writable if writes else readable):
                raise PermissionError(f"sandbox: {event} is not allowed")
            return
        positions = filesystem.get(event)
        if positions is not None:
            allowed = readable if event in listings else writable
            for position in positions:
                path = args[position] if position < len(args) else None
                if not inside(path, allowed):
                    raise PermissionError(f"sandbox: {event} is not allowed")

    _sys.addaudithook(hook)
""".replace("@ALLOWED_IMPORTS@", repr(sorted(ALLOWED_IMPORTS))).replace(
    "@BANNED_CALLS@", repr(sorted(BANNED_CALLS))
)

#: The child's whole program. Two versions rather than one with branches: the
#: snippet has to meet exactly the library it was written for, and a runner that
#: imports both would make a FireDucks failure look like a Polars one.
_POLARS_RUNNER: Final = (
    _GUARD
    + """\
import json, sys, pathlib
import polars as pl

_dir = pathlib.Path(sys.argv[1])
df = pl.read_parquet(_dir / "input.parquet")
result = None
fig = None

try:
    _src = (_dir / "snippet.py").read_text(encoding="utf-8")
    # A fresh namespace holding what the coder's prompt promises and nothing
    # else: the runner's own sys, pathlib and _dir stay out of the snippet's reach.
    # __name__ is what 0.9.0 gave the snippet, and libraries that walk the stack
    # (FireDucks looks for the user's frame by it) expect every module to have one.
    _ns = {
        "__builtins__": _safe_builtins,
        "__name__": "__main__",
        "df": df,
        "pl": pl,
        "result": None,
        "fig": None,
    }
    _install_audit_hook(_dir)
    exec(compile(_src, "snippet.py", "exec"), _ns)
    result = _ns.get("result")
    fig = _ns.get("fig")
    # A bare expression is a question about df, not an answer: its repr would
    # come back as the result. Evaluated against df as the snippet left it, a
    # 1x1 answer then takes the same path as any other frame.
    if isinstance(result, pl.Expr):
        result = _ns.get("df", df).select(result)
    # A LazyFrame is a query plan, not an answer. Collecting it here rather than
    # rejecting it keeps the guide's lazy-first advice usable, and doing it
    # inside the try means a plan that fails to execute reports the real error.
    if isinstance(result, pl.LazyFrame):
        result = result.collect()
except BaseException:
    import traceback
    (_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    raise SystemExit(1)

out = {}
if isinstance(result, (pl.DataFrame, pl.Series)):
    frame = result.to_frame() if isinstance(result, pl.Series) else result
    frame.write_parquet(_dir / "result.parquet")
    out["kind"] = "frame"
    out["rows"] = frame.height
    out["columns"] = frame.columns
elif result is not None:
    try:
        json.dumps(result)
        out["kind"] = "value"
        out["value"] = result
    except TypeError:
        out["kind"] = "repr"
        out["value"] = repr(result)[:2000]
else:
    out["kind"] = "none"

(_dir / "result.json").write_text(json.dumps(out), encoding="utf-8")
"""
)

_FIREDUCKS_RUNNER: Final = (
    _GUARD
    + """\
import json, sys, pathlib
import fireducks.pandas as pd

_dir = pathlib.Path(sys.argv[1])
df = pd.read_parquet(_dir / "input.parquet")
result = None
fig = None

try:
    _src = (_dir / "snippet.py").read_text(encoding="utf-8")
    # See the Polars runner: what the prompt promises, and nothing of ours.
    _ns = {
        "__builtins__": _safe_builtins,
        "__name__": "__main__",
        "df": df,
        "pd": pd,
        "result": None,
        "fig": None,
    }
    _install_audit_hook(_dir)
    exec(compile(_src, "snippet.py", "exec"), _ns)
    result = _ns.get("result")
    fig = _ns.get("fig")
except BaseException:
    import traceback
    (_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    raise SystemExit(1)

out = {}
# A FireDucks frame is not a pandas frame, so duck-typing on to_pandas is what
# catches both it and anything pandas-shaped a fallback handed back.
_frame = None
if hasattr(result, "to_pandas"):
    _frame = result.to_pandas()
elif type(result).__module__.split(".")[0] in ("pandas", "fireducks"):
    _frame = result

if _frame is not None:
    if hasattr(_frame, "to_frame") and getattr(_frame, "ndim", 2) == 1:
        _frame = _frame.to_frame()
    # .names, not .name: a MultiIndex from a groupby on several keys has a None
    # .name, and checking it dropped every key column. Duck-typed for FireDucks.
    if any(n is not None for n in getattr(_frame.index, "names", [None])):
        _frame = _frame.reset_index()
    try:
        _frame.to_parquet(_dir / "result.parquet", index=False)
    except Exception:
        # A row picked out of a frame is a Series of mixed types, and an object
        # column holding both text and numbers has no Arrow type. Rendering
        # those as text keeps the answer instead of losing it to the handover.
        for _col in _frame.columns:
            if _frame[_col].dtype == "object":
                _frame[_col] = _frame[_col].astype(str)
        _frame.to_parquet(_dir / "result.parquet", index=False)
    out["kind"] = "frame"
    out["rows"] = int(len(_frame))
    out["columns"] = [str(c) for c in _frame.columns]
elif result is not None:
    # A pandas reduction returns a numpy scalar, which json cannot serialise, so
    # a correct answer would arrive as the string "np.int64(20)". Unwrap it to
    # the Python number it already is.
    if getattr(result, "ndim", None) == 0 and hasattr(result, "item"):
        result = result.item()
    try:
        json.dumps(result)
        out["kind"] = "value"
        out["value"] = result
    except TypeError:
        out["kind"] = "repr"
        out["value"] = repr(result)[:2000]
else:
    out["kind"] = "none"

(_dir / "result.json").write_text(json.dumps(out), encoding="utf-8")
"""
)

#: pandas and FireDucks share a runner because they share an API. Only the
#: import differs, and swapping it is what makes the two directly comparable:
#: identical generated code, a different library underneath.
_PANDAS_RUNNER: Final = _FIREDUCKS_RUNNER.replace(
    "import fireducks.pandas as pd", "import pandas as pd"
)

_RUNNERS: Final[dict[Engine, str]] = {
    Engine.POLARS: _POLARS_RUNNER,
    Engine.PANDAS: _PANDAS_RUNNER,
    Engine.FIREDUCKS: _FIREDUCKS_RUNNER,
}


@dataclass(slots=True, frozen=True)
class Limits:
    """Resource ceilings for the child process.

    Enforced through ``resource.setrlimit`` on POSIX. **Windows has no
    equivalent and these are silently unavailable there** — the timeout and the
    AST gate are the only limits that apply. SECURITY.md says so plainly.
    """

    timeout_seconds: float = 60.0
    cpu_seconds: int = 60
    address_space_bytes: int = 4 * 1024**3
    file_size_bytes: int = 256 * 1024**2
    #: RLIMIT_NPROC, or None to leave it alone — the default.
    #:
    #: §7 lists it, but it is per-UID rather than per-process: it counts every
    #: process the user already has, so any workable cap is either far above
    #: anything a snippet could reach or instantly fatal. Worse, it caps threads
    #: too, and polars spawns them at import, so a low value panics before the
    #: snippet runs. Forking is prevented by the gate refusing os, subprocess
    #: and multiprocessing instead.
    processes: int | None = None


DEFAULT_LIMITS: Final = Limits()
#: Signal raised when RLIMIT_CPU is breached; absent on Windows.
_SIGXCPU: Final = getattr(signal, "SIGXCPU", 24)
#: Seconds between the soft and hard CPU limits, so SIGXCPU lands first.
_CPU_GRACE: Final = 5


@dataclass(slots=True)
class SandboxResult:
    """What came back. ``ok`` is false for a refusal, a crash or a timeout."""

    ok: bool
    kind: str = "none"
    value: Any = None
    frame: pl.DataFrame | None = None
    stdout: str = ""
    stderr: str = ""
    traceback: str = ""
    refused: list[str] = field(default_factory=list)
    timed_out: bool = False
    #: True when any rlimit was applied (POSIX only).
    limits_enforced: bool = os.name == "posix"
    #: True when the address-space cap was applied. Linux only — see Limits.
    memory_capped: bool = _MEMORY_CAP_SUPPORTED
    #: True when the child ran under OS isolation (bubblewrap, Linux only).
    isolated: bool = False

    @property
    def summary(self) -> str:
        if self.refused:
            return "refused by the static gate"
        if self.timed_out:
            return "exceeded its time limit"
        if not self.ok:
            return "raised an exception"
        if self.kind == "frame" and self.frame is not None:
            return f"{self.frame.height} rows x {self.frame.width} columns"
        return f"{self.value!r}"


def run(
    source: str,
    frame: pl.DataFrame,
    *,
    limits: Limits = DEFAULT_LIMITS,
    gate: Verdict | None = None,
    engine: Engine = Engine.POLARS,
    isolation: Isolation = Isolation.AUTO,
) -> SandboxResult:
    """Screen ``source``, then run it against ``frame`` in a child process.

    The snippet receives ``df`` and is expected to assign ``result``. It sees a
    Parquet copy of ``frame`` in a scratch directory, never the original file,
    so it cannot reach anything the caller did not hand it.

    ``engine`` decides which library ``df`` arrives as. Parquet is the handover
    either way, so the result comes back as a Polars frame whichever was used.

    ``isolation`` decides whether the child also runs under bubblewrap. With
    ``AUTO`` it does wherever that works, and ``SandboxResult.isolated`` says
    whether it did.

    Raises:
        IsolationError: if ``isolation`` is ``REQUIRED`` and this machine cannot
            isolate. Nothing has run by then.
    """
    verdict = gate if gate is not None else check(source)
    if not verdict.allowed:
        return SandboxResult(ok=False, refused=list(verdict.reasons))
    bwrap = bwrap_for(isolation)

    # ignore_cleanup_errors: on Windows a killed child can still hold a handle to
    # input.parquet when the directory is torn down, and a PermissionError there
    # would mask the real result.
    with tempfile.TemporaryDirectory(
        prefix="insightsmith-", ignore_cleanup_errors=True
    ) as workspace:
        work = Path(workspace)
        (work / "snippet.py").write_text(source, encoding="utf-8")
        (work / "runner.py").write_text(_RUNNERS[engine], encoding="utf-8")
        frame.write_parquet(work / "input.parquet")

        completed, timed_out = _spawn(work, limits, bwrap)
        outcome = _outcome(work, completed, timed_out)
    outcome.isolated = bwrap is not None
    return outcome


def _outcome(
    work: Path, completed: subprocess.CompletedProcess[str], timed_out: bool
) -> SandboxResult:
    if timed_out:
        return SandboxResult(ok=False, timed_out=True, stderr="killed after the time limit")

    error = work / "error.txt"
    if completed.returncode != 0:
        # A resource limit kills by signal, leaving no Python traceback. Say
        # which limit was hit rather than implying the code raised.
        killed = _killed_by(completed.returncode)
        return SandboxResult(
            ok=False,
            stdout=completed.stdout,
            stderr=completed.stderr,
            traceback=(
                error.read_text(encoding="utf-8")
                if error.is_file()
                else (killed or completed.stderr or "the snippet exited non-zero")
            ),
            timed_out=completed.returncode == -_SIGXCPU,
        )
    return _collect(work, completed)


def _killed_by(returncode: int) -> str:
    """Describe a signal death, which is what a breached rlimit looks like."""
    if returncode >= 0:
        return ""
    try:
        name = signal.Signals(-returncode).name
    except ValueError:  # pragma: no cover - unknown signal number
        return f"killed by signal {-returncode}"
    explanation = {
        "SIGXCPU": "exceeded the CPU time limit — it is probably looping",
        "SIGXFSZ": "tried to write a file larger than the limit allows",
        "SIGKILL": "was killed outright — a resource limit or the OS out-of-memory killer",
        "SIGSEGV": "crashed",
    }.get(name, "was killed")
    return f"the snippet {explanation} ({name})"


def _spawn(
    work: Path, limits: Limits, bwrap: str | None = None
) -> tuple[subprocess.CompletedProcess[str], bool]:
    command = [sys.executable, "-I", str(work / "runner.py"), str(work)]
    if bwrap is not None:
        command = bwrap_command(bwrap, work, command)
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv, no shell, see module docstring
            command,
            capture_output=True,
            text=True,
            timeout=limits.timeout_seconds,
            check=False,
            cwd=work,
            env=_scrubbed_env(work),
            stdin=subprocess.DEVNULL,
            preexec_fn=_apply_limits(limits) if os.name == "posix" else None,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(command, 1, "", ""), True
    except OSError as exc:
        # bubblewrap passed its trial run, so this is it vanishing mid-session:
        # a failed run the coder can report, not a crash.
        if bwrap is None:
            raise
        failed = subprocess.CompletedProcess(command, 1, "", f"could not start bubblewrap: {exc}")
        return failed, False
    if bwrap is not None:
        completed.returncode = returncode(completed.returncode)
    return completed, False


#: One cap for every thread pool the child might start.
_THREADS: Final = "4"
_THREAD_VARIABLES: Final = (
    "POLARS_MAX_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_MAX_THREADS",
)


def _scrubbed_env(work: Path | None = None) -> dict[str, str]:
    """A minimal environment: no credentials, no proxies, no PYTHON* settings."""
    keep = ["PATH", "LANG", "LC_ALL", "TMPDIR"]
    if os.name == "nt":
        # Windows needs more than POSIX to start a process at all, and its temp
        # directory lives in TEMP/TMP rather than TMPDIR. Stripping these left
        # the child unable to probe its own CPU.
        keep += [
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "PATHEXT",
            "COMSPEC",
            "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE",
        ]
    env = {name: os.environ[name] for name in keep if name in os.environ}

    # Bound every thread pool explicitly. RLIMIT_NPROC cannot do it (see Limits),
    # and an unbounded pool on a many-core box is its own denial of service. The
    # BLAS and OpenMP pools matter as much as polars': OpenBLAS starts one thread
    # per core, and on a 128-core machine under RLIMIT_AS importing scipy.stats
    # fails with "failed to map segment", or as a KeyboardInterrupt mid-import.
    for variable in _THREAD_VARIABLES:
        env[variable] = _THREADS

    # The parent already imported polars on this machine, so the CPU check has
    # passed. Re-running it here is not a second safety net: with a minimal
    # environment the CPUID probe can fail, and polars reads an empty flag set as
    # "every flag missing" rather than "could not detect", raising
    # `unknown feature flag: 'sse3'` before the snippet runs.
    env["POLARS_SKIP_CPU_CHECK"] = "1"

    # matplotlib reads ~/.config/matplotlib unless told otherwise, which is
    # outside what the runner's audit hook lets the child read. A fresh work dir
    # means a fresh font cache, but the hook keeps the scan to matplotlib's own
    # fonts and the rebuild measured 0.08 s, so no cache is kept between runs.
    if work is not None:
        env["MPLCONFIGDIR"] = str(work)

    # The runner's audit hook refuses to start processes, and joblib's process
    # pool (n_jobs=-1 in scikit-learn) then fails with an error that names
    # neither. Told up front, joblib runs the same work on threads.
    env["JOBLIB_MULTIPROCESSING"] = "0"
    return env


def _apply_limits(limits: Limits) -> Callable[[], None]:
    """Build the preexec callable that caps the child's resources."""

    def apply() -> None:  # pragma: no cover - runs in the forked child
        import resource

        # Soft below hard on purpose. With both equal, SIGXCPU and SIGKILL
        # arrive together and the kill looks unexplained; the gap lets SIGXCPU
        # terminate it cleanly so the cause is legible.
        resource.setrlimit(
            resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds + _CPU_GRACE)
        )
        # RLIMIT_AS caps *virtual* address space, and Rust allocators reserve it
        # far in excess of what they touch. On Linux a polars import peaks around
        # 400 MB and the cap is safe; on Darwin the reservation is large enough
        # that a virtual cap kills the import before any snippet runs. Applied
        # only where it has been verified to leave legitimate work alone.
        if _MEMORY_CAP_SUPPORTED and limits.address_space_bytes:
            resource.setrlimit(
                resource.RLIMIT_AS, (limits.address_space_bytes, limits.address_space_bytes)
            )
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.file_size_bytes, limits.file_size_bytes))
        if limits.processes is not None:
            resource.setrlimit(resource.RLIMIT_NPROC, (limits.processes, limits.processes))

    return apply


def _collect(work: Path, completed: subprocess.CompletedProcess[str]) -> SandboxResult:
    manifest = work / "result.json"
    if not manifest.is_file():
        return SandboxResult(
            ok=False,
            stdout=completed.stdout,
            stderr=completed.stderr,
            traceback="the snippet produced no result",
        )

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    kind = str(payload.get("kind", "none"))
    frame = None
    if kind == "frame":
        frame = pl.read_parquet(work / "result.parquet")
    return SandboxResult(
        ok=True,
        kind=kind,
        value=payload.get("value"),
        frame=frame,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
