"""OS-level isolation for the sandbox's child process.

Every other layer in ``sandbox.py`` is a filter: the gate reads the snippet, the
audit hook watches what the Python runtime reports, and native code walks past
both. This one is a wall. On Linux with bubblewrap installed, the child runs in
namespaces of its own:

* no network at all, not even loopback;
* a read-only view of the system libraries and of the Python installation;
* its scratch directory as the only place it can write;
* nothing of the user's home directory, ``/etc`` or any other file it was not
  handed;
* killed with the parent, so a timeout leaves nothing running behind it.

Linux only. macOS has ``sandbox-exec``, deprecated and untestable here, and
Windows has nothing comparable without administrator rights. On both, the
filters are what there is, and SECURITY.md says so.

bubblewrap can be installed and still fail: inside most containers, and where
the kernel refuses unprivileged user namespaces. So availability is decided by
running Python under it once, never by finding the binary.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Final

from insightsmith.errors import IsolationError

__all__ = [
    "Isolation",
    "bwrap_command",
    "bwrap_for",
    "required_message",
    "returncode",
    "unavailable_reason",
]


class Isolation(str, Enum):
    """``[sandbox] isolation`` in the config file."""

    #: Isolate when it works here, run with the filters alone when it does not.
    AUTO = "auto"
    #: Refuse to run generated code without isolation.
    REQUIRED = "required"
    #: Never isolate.
    OFF = "off"


#: Top-level system directories. On a merged-/usr system they are symlinks into
#: /usr, and are recreated as symlinks rather than bound twice.
_SYSTEM_DIRS: Final = ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
#: The only files from /etc the child gets: where the loader finds shared
#: libraries, and the local time zone. /etc/hostname, /etc/passwd and the rest
#: stay out.
_SYSTEM_FILES: Final = ("/etc/ld.so.cache", "/etc/localtime")
#: Seconds the trial run may take. It imports polars, the slow part.
_PROBE_TIMEOUT: Final = 60
#: What the trial run proves: Python starts, and the one library every runner
#: imports loads with its native code.
_PROBE_SOURCE: Final = "import polars"
#: Links followed on the way to the interpreter before giving up, as the kernel
#: gives up on a path after 40.
_MAX_LINK_HOPS: Final = 40


def bwrap_command(binary: str, work: Path, command: Sequence[str]) -> list[str]:
    """The argv that runs ``command`` under bubblewrap, writing only to ``work``.

    The order matters: ``/tmp`` is mounted before anything under it is bound,
    and the root is made read-only last, so the directories bubblewrap creates
    to hold the binds cannot be written to either.
    """
    scratch = str(work)
    argv = [
        binary,
        "--unshare-all",  # every namespace, the network's included
        "--die-with-parent",  # a timeout that kills the sandbox kills the snippet
        "--new-session",  # no way back to the terminal it was started from
        "--hostname",
        "insightsmith",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",  # noqa: S108 - a private tmpfs inside the sandbox, not a shared directory
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for path in _SYSTEM_DIRS:
        if Path(path).is_symlink():
            argv += ["--symlink", str(Path(path).readlink()), path]
        elif Path(path).is_dir():
            argv += ["--ro-bind", path, path]
    for path in _SYSTEM_FILES:
        argv += ["--ro-bind-try", path, path]
    roots = _python_roots()
    for path in [*roots, *_links_into(roots)]:
        argv += ["--ro-bind", path, path]
    argv += [
        "--bind",
        scratch,
        scratch,
        "--remount-ro",
        "/",
        "--chdir",
        scratch,
        # Libraries that cache in the home directory or write temporary files
        # find somewhere they may write, and it is thrown away with the rest.
        "--setenv",
        "HOME",
        scratch,
        "--setenv",
        "TMPDIR",
        scratch,
        "--",
        *command,
    ]
    return argv


def bwrap_for(mode: Isolation) -> str | None:
    """The bubblewrap to run the child under, or ``None`` to run it as it is.

    Raises:
        IsolationError: if ``mode`` is ``REQUIRED`` and isolation cannot be had.
    """
    if mode is Isolation.OFF:
        return None
    binary, reason = _probe()
    if reason is None:
        return binary
    if mode is Isolation.REQUIRED:
        raise IsolationError(required_message(reason))
    return None


def unavailable_reason() -> str | None:
    """Why isolation cannot be used on this machine, or ``None`` when it can."""
    return _probe()[1]


def required_message(reason: str) -> str:
    """What to say when ``required`` meets a machine that cannot isolate."""
    if sys.platform.startswith("linux"):
        fix = 'Install bubblewrap, or set isolation = "auto" to run without it.'
    else:
        fix = 'Set isolation = "auto" or "off" on this platform.'
    return f'[sandbox] isolation is "required", but {reason}. {fix}'


def returncode(code: int) -> int:
    """The child's own return code, from what bubblewrap reports.

    bubblewrap exits with 128 plus the signal number when the child is killed by
    a signal, where ``subprocess`` gives a negative number. The sandbox reads a
    negative number as a breached resource limit, so translate it back.
    """
    if 128 < code <= 128 + 64:
        return -(code - 128)
    return code


@functools.lru_cache(maxsize=1)
def _probe() -> tuple[str | None, str | None]:
    """``_detect``, once per process: the trial run costs a polars import."""
    return _detect()


def _detect() -> tuple[str | None, str | None]:
    """The bubblewrap binary and ``None``, or ``None`` and why it cannot be used."""
    if not sys.platform.startswith("linux"):
        return None, "OS isolation is available only on Linux"
    binary = shutil.which("bwrap")
    if binary is None:
        return None, "bubblewrap (bwrap) is not installed"
    exposed = _too_broad(_python_roots())
    if exposed is not None:
        return None, f"Python is installed at {exposed}, and binding it would expose your files"

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "POLARS_SKIP_CPU_CHECK": "1",
        "POLARS_MAX_THREADS": "1",
    }
    with tempfile.TemporaryDirectory(prefix="insightsmith-probe-") as scratch:
        command = [sys.executable, "-I", "-c", _PROBE_SOURCE]
        try:
            done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                bwrap_command(binary, Path(scratch), command),
                capture_output=True,
                text=True,
                timeout=_PROBE_TIMEOUT,
                check=False,
                env=env,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f"bubblewrap is installed but cannot start a sandbox here ({exc})"
    if done.returncode != 0:
        lines = [line for line in done.stderr.strip().splitlines() if line.strip()]
        detail = lines[-1].strip() if lines else f"exit status {done.returncode}"
        return None, f"bubblewrap is installed but cannot start a sandbox here ({detail})"
    return binary, None


def _python_roots() -> list[str]:
    """The directories the child's Python needs, outermost only.

    Both the path as Python reports it and its real path are kept: the child is
    started by the first, and symlinks inside a virtualenv point at the second.

    ``site-packages`` directories on ``sys.path`` count too, wherever they are.
    ``uv run --with`` and similar tools chain environments together with
    ``.pth`` files, and a package that imports here must import in the child.
    The rest of ``sys.path`` stays out: its first entry is the script's own
    folder, or the working directory, and either can be the user's data.
    """
    candidates = {
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
        str(Path(sys.executable).resolve().parent.parent),
    }
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        candidates.add(sysconfig.get_path(key))
    for entry in sys.path:
        if entry and Path(entry).name in ("site-packages", "dist-packages"):
            candidates.add(entry)
    paths = set()
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            paths.add(os.path.normpath(Path(candidate).absolute()))
            paths.add(str(Path(candidate).resolve()))
    roots: list[str] = []
    for path in sorted(paths):
        if not any(path == root or path.startswith(root.rstrip(os.sep) + os.sep) for root in roots):
            roots.append(path)
    return roots


def _links_into(roots: Sequence[str]) -> list[str]:
    """Links on the way to the interpreter that lead into ``roots`` from outside.

    The interpreter is often reached through a link outside every bound
    directory: a uv venv's python points into ``cpython-3.13-linux-x86_64-gnu``,
    a link to ``cpython-3.13.18-linux-x86_64-gnu``, and newer Pythons report only
    the second. Bound at its own path, such a link resolves inside as it does
    outside, and shows nothing that is not bound already.

    The interpreter's path is walked as the kernel will walk it in the sandbox.
    A link inside a bound directory is there as a link, and is followed. A link
    that leads anywhere else is never bound: inside, it is a plain directory
    holding only what is bound beneath it. So ``/home -> /var/home`` cannot bring
    a home directory in.
    """
    bound = [*roots, "/usr"]
    real_roots = [os.path.realpath(root) for root in bound]
    recreated = {path for path in _SYSTEM_DIRS if Path(path).is_symlink()}
    extra: list[str] = []
    pending = [sys.executable, getattr(sys, "_base_executable", "")]
    seen: set[str] = set()
    while pending and len(seen) < _MAX_LINK_HOPS:
        path = pending.pop()
        if not path or not Path(path).is_absolute() or path in seen:
            continue
        seen.add(path)
        parts = Path(path).parts
        current = Path(parts[0])
        for index, part in enumerate(parts[1:], start=1):
            current = current / part
            literal = str(current)
            if not current.is_symlink() or literal in bound:
                continue  # a bind's own path is a directory inside, never a link
            if literal in recreated or any(_inside(literal, root) for root in bound):
                rest = parts[index + 1 :]
                pending.append(os.path.normpath(current.parent.joinpath(current.readlink(), *rest)))
                break
            real = os.path.realpath(current)
            if any(real == root or _inside(real, root) for root in real_roots):
                extra.append(literal)
                bound.append(literal)
    return extra


def _inside(path: str, root: str) -> bool:
    """Whether ``path`` lies strictly below ``root``."""
    return path.startswith(root.rstrip(os.sep) + os.sep)


def _too_broad(roots: Sequence[str]) -> str | None:
    """A root that would bind the home directory, or the whole filesystem, if any.

    A Python built with ``--prefix=$HOME`` keeps its libraries in ``~/lib``.
    Binding that would hand the child every file the user owns, and calling the
    result isolated would be worse than not isolating.
    """
    home = str(Path("~").expanduser().resolve())
    for root in roots:
        if root == os.sep or home == root or home.startswith(root.rstrip(os.sep) + os.sep):
            return root
    return None
