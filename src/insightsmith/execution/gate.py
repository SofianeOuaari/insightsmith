"""Static screening of generated code, before anything is executed.

This is the cheapest of the six layers in design doc §7 and the only one that
runs before a process exists. It is written as an **allowlist**: anything not
explicitly permitted is refused. A denylist of dangerous names is unwinnable —
``__import__``, ``getattr``, attribute chains through ``__class__`` and a dozen
other routes all reach the same places — so the gate permits a small set of
imports and refuses every construct that can name something dynamically.

It assumes the model may produce dangerous code *by accident*, which is the
realistic threat. It is emphatically not proof against someone deliberately
crafting a bypass; see SECURITY.md.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "ALLOWED_IMPORTS",
    "BANNED_CALLS",
    "ESCAPE_ATTRIBUTES",
    "FILE_IO_METHODS",
    "Verdict",
    "check",
]

#: Roots a snippet may import. Submodules of these are fine; nothing else is.
ALLOWED_IMPORTS: Final = frozenset(
    {
        # the analysis stack §7 allows
        "polars",
        "pandas",
        "fireducks",
        "numpy",
        "scipy",
        "sklearn",
        "statsmodels",
        "matplotlib",
        "plotly",
        "seaborn",
        # harmless stdlib an analysis genuinely needs
        "math",
        "statistics",
        "datetime",
        "decimal",
        "fractions",
        "itertools",
        "functools",
        "collections",
        "re",
        "json",
        "typing",
        "dataclasses",
        "enum",
        "random",
        "textwrap",
        "warnings",
    }
)

#: Builtins that either execute strings or reach objects by name. ``getattr``
#: and friends are here because a name computed at runtime defeats every static
#: check that follows it.
BANNED_CALLS: Final = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
        "help",
        "exit",
        "quit",
    }
)

#: Names that are gateways out of the sandbox even without a call.
BANNED_NAMES: Final = frozenset({"__builtins__", "__loader__", "__spec__", "__debug__"})

#: Module names that lead out of the sandbox when reached as an attribute.
#: Allowed stdlib modules carry several of these as plain attributes
#: (``dataclasses.inspect``, ``typing.sys``), so an allowlist on the import
#: statement alone does not keep a snippet from walking to ``os``. Refusing the
#: attribute by name is blunt: a column called ``code`` or ``site`` must now be
#: read with brackets, and the refusal says so.
ESCAPE_ATTRIBUTES: Final = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "inspect",
        "importlib",
        "builtins",
        "socket",
        "shutil",
        "pathlib",
        "io",
        "ctypes",
        "gc",
        "types",
        "pickle",
        "marshal",
        "posix",
        "nt",
        "signal",
        "threading",
        "multiprocessing",
        "asyncio",
        "tempfile",
        "glob",
        "runpy",
        "code",
        "pty",
        "platform",
        "sysconfig",
        "site",
        "urllib",
        "http",
        "linecache",
        "pkgutil",
        "zipimport",
        "codecs",
    }
)


#: Library calls that read a file. polars does its file I/O in Rust, where no
#: Python-level hook sees it, so the gate is the only place it can be stopped.
#: The snippet's only data is ``df``: nothing it needs is in another file.
_READS: Final = re.compile(r"^(read|scan)_")

#: Library calls that write a file, or load one, when they are given a target.
#: Called with no target, ``write_csv()``, ``to_csv()`` and ``to_json()`` return
#: a string, which is a legitimate answer, so only a call that names somewhere
#: to write is refused.
_WRITES: Final = re.compile(r"^(write|sink)_")
FILE_IO_METHODS: Final = frozenset(
    {
        "to_csv",
        "to_parquet",
        "to_pickle",
        "to_excel",
        "to_json",
        "to_feather",
        "to_hdf",
        "to_sql",
        "to_stata",
        "to_orc",
        "to_html",
        "to_xml",
        "to_latex",
        "to_markdown",
        "to_clipboard",
        "savefig",
        "write_image",
        "write_html",
        "tofile",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "load",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "memmap",
        "read_pickle",
        "from_pickle",
        "serialize",
        "deserialize",
    }
)
#: Keywords that name a target. ``**options`` counts too: what it holds cannot
#: be read from the source.
_TARGET_KEYWORDS: Final = frozenset({"file", "path", "path_or_buf", "buf", "fname"})


@dataclass(slots=True)
class Verdict:
    """Whether the snippet may run, and why not if it may not."""

    allowed: bool
    reasons: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.allowed


def check(source: str) -> Verdict:
    """Screen a snippet. Returns a :class:`Verdict`; never raises on bad code."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return Verdict(False, [f"line {exc.lineno or 0}: not valid Python ({exc.msg})"])

    reasons: list[str] = []
    for node in ast.walk(tree):
        reasons.extend(_inspect(node))
    return Verdict(not reasons, reasons)


def _inspect(node: ast.AST) -> list[str]:
    line = getattr(node, "lineno", 0)

    if isinstance(node, ast.Import):
        return [
            f"line {line}: import of {alias.name!r} is not allowed"
            for alias in node.names
            if _root(alias.name) not in ALLOWED_IMPORTS
        ]

    if isinstance(node, ast.ImportFrom):
        # `from . import x` has no module name and no place in a snippet.
        module = node.module or ""
        if node.level or _root(module) not in ALLOWED_IMPORTS:
            return [f"line {line}: import from {module or '.'!r} is not allowed"]
        # Private names are where allowed modules keep what they import:
        # `from random import _os` is the os module under another name.
        return [
            f"line {line}: importing the private name {alias.name!r} is not allowed"
            for alias in node.names
            if alias.name.startswith("_")
        ]

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return _file_io(node.func.attr, node, line)

    if isinstance(node, ast.Attribute):
        # Dunder and private attributes are how you walk from any object to the
        # interpreter: ().__class__.__base__.__subclasses__() and friends.
        if node.attr.startswith("_"):
            return [f"line {line}: attribute {node.attr!r} is not allowed"]
        if node.attr in ESCAPE_ATTRIBUTES:
            return [
                f"line {line}: attribute {node.attr!r} is not allowed, because it names a "
                f'module outside the sandbox. A column of that name is read as df["{node.attr}"]'
            ]
        return []

    # Refused in every position, not only when called: `f = __import__` and
    # then `f("os")` is the same call under a name the gate cannot see.
    if isinstance(node, ast.Name) and node.id in BANNED_CALLS | BANNED_NAMES:
        return [f"line {line}: {node.id} is not allowed"]

    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return [f"line {line}: global/nonlocal is not allowed"]

    if isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
        return [f"line {line}: async code is not allowed"]

    return []


def _file_io(name: str, call: ast.Call, line: int) -> list[str]:
    """Refuse a library call that reads a file, or writes one to a named target."""
    if _READS.match(name):
        return [
            f"line {line}: {name}() reads a file, which a snippet may not do. Its only "
            "data is `df`, which is already loaded"
        ]
    if _WRITES.match(name) or name in FILE_IO_METHODS:
        has_target = bool(call.args) or any(
            keyword.arg is None or keyword.arg in _TARGET_KEYWORDS for keyword in call.keywords
        )
        if has_target:
            return [
                f"line {line}: {name}() with a target writes or loads a file, which a "
                "snippet may not do. Exporting is done by the CLI after the run, not by "
                "the snippet: assign the frame to `result` instead"
            ]
    return []


def _root(dotted: str) -> str:
    return dotted.split(".", 1)[0]
