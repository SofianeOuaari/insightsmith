"""The public API: what ``insightsmith`` exports, and nothing else.

From 1.0.0 these names follow semantic versioning. Changing this list is a
decision, so it is pinned here rather than inferred.
"""

from __future__ import annotations

import insightsmith

PUBLIC = {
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
}


def test_the_public_api_is_exactly_what_all_declares() -> None:
    # FIXES X4
    assert set(insightsmith.__all__) == PUBLIC
    assert len(insightsmith.__all__) == len(PUBLIC), "no name is listed twice"


def test_every_public_name_resolves() -> None:
    # FIXES X4: `from insightsmith import *` imports exactly __all__, so each must exist.
    missing = [name for name in insightsmith.__all__ if not hasattr(insightsmith, name)]
    assert missing == []


def test_the_readme_example_runs_on_the_public_api(tmp_path) -> None:
    # FIXES X4: the library section of the README uses only these names.
    path = tmp_path / "sales.csv"
    path.write_text("region,revenue\nnorth,120\nsouth,80\n", encoding="utf-8")

    spec = insightsmith.sniff(path)
    frame = insightsmith.load(spec)
    result = insightsmith.profile(spec)

    assert spec.format is insightsmith.Format.CSV
    assert frame.collect().height == 2
    assert isinstance(result, insightsmith.Profile)
    assert result.summary()
