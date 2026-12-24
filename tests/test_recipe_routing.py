"""Which recipe a question reaches, measured against labelled questions.

A small model copies the one recipe it is handed, so a question routed to the
wrong shape is usually a wrong answer. These sets were labelled before any
recipe was edited: each question lists every recipe that would answer it. Fix
the book or the router when this fails, never the sets.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from insightsmith.engine import Engine, spec_for
from insightsmith.knowledge.retrieve import reference

DATA = Path(__file__).parent / "data"

#: Questions in each set, so a truncated file cannot pass as a better router.
SIZES = {"benchmark": 23, "heldout": 40, "independent": 112}

#: Questions routed to a recipe that fits, measured on the shipped books (the
#: polars and pandas books route alike). A change that routes fewer fails; one
#: that routes more should raise these.
LEVELS = {"benchmark": 13, "heldout": 13, "independent": 45}


def _labelled() -> dict[str, list[dict[str, Any]]]:
    sets: dict[str, list[dict[str, Any]]] = {"benchmark": [], "heldout": []}
    for row in json.loads((DATA / "recipe_routing.json").read_text(encoding="utf-8")):
        sets[row["set"]].append(row)
    independent = DATA / "recipe_routing_independent.json"
    sets["independent"] = json.loads(independent.read_text(encoding="utf-8"))
    return sets


def _routed_to(question: str, book: str) -> int | None:
    rendered = reference(question, budget=1100, limit=1, guide=book, by_shape=True)
    match = re.match(r"#+ (\d+)", rendered)
    return int(match.group(1)) if match else None


def test_the_labelled_sets_are_whole() -> None:
    assert {name: len(rows) for name, rows in _labelled().items()} == SIZES


@pytest.mark.parametrize("engine", [Engine.POLARS, Engine.PANDAS])
@pytest.mark.parametrize("name", list(LEVELS))
def test_routing_does_not_get_worse(engine: Engine, name: str) -> None:
    """# FIXES RC4: a book or router change that misroutes more questions fails here."""
    book = spec_for(engine).recipes
    routed = [(row, _routed_to(row["q"], book)) for row in _labelled()[name]]

    misrouted = [
        f"{row['id']} got {got}, wants {row['accept']}"
        for row, got in routed
        if got not in row["accept"]
    ]
    good = len(routed) - len(misrouted)

    assert good >= LEVELS[name], f"{good} of {len(routed)} routed well. " + "; ".join(misrouted)
