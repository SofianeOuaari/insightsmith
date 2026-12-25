"""insightsmith — an agentic data consultant that runs on your own hardware.

The ``ismith`` command line is the product. As a library, this package offers
the deterministic front of it: detect a source's real format, load it as a
Polars ``LazyFrame``, and profile it.

The names in ``__all__`` are the public API and follow semantic versioning from
1.0.0. Everything else, every submodule included, is internal and may change in
any release.
"""

from importlib.metadata import PackageNotFoundError, version

from insightsmith.errors import (
    InsightsmithError,
    MissingDependencyError,
    UnsupportedFormatError,
)
from insightsmith.io.loaders import load
from insightsmith.io.sniff import Compression, Dialect, Format, SourceSpec, sniff
from insightsmith.profiling import ColumnProfile, Profile, profile

try:
    __version__ = version("insightsmith")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    __version__ = "0.0.0+unknown"

__all__ = [
    "ColumnProfile",
    "Compression",
    "Dialect",
    "Format",
    "InsightsmithError",
    "MissingDependencyError",
    "Profile",
    "SourceSpec",
    "UnsupportedFormatError",
    "__version__",
    "load",
    "profile",
    "sniff",
]
