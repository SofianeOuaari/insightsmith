"""Proposing analyses worth running.

The prompt is deliberately constrained: ranked objects with a fixed shape, and
any idea naming a column the card does not contain is dropped. That single check
removes most hallucination for the price of a set membership test (§6) — a model
that invents ``customer_lifetime_value`` cannot smuggle it past a column list.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Final

from insightsmith.agents.base import Agent
from insightsmith.errors import ProviderError
from insightsmith.profiling.card import DatasetCard

__all__ = ["Idea", "IdeationAgent", "unknown_columns", "validate_ideas"]

MAX_IDEAS: Final = 8
_EFFORT = ("low", "medium", "high")
_ARTIFACTS = ("table", "chart", "number", "model")

IDEA_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "ideas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "rationale": {"type": "string"},
                    "method": {"type": "string"},
                    "columns": {"type": "array", "items": {"type": "string"}},
                    "expected_artifact": {"type": "string", "enum": list(_ARTIFACTS)},
                    "effort": {"type": "string", "enum": list(_EFFORT)},
                },
                # Only what validation actually enforces. The rest is welcome
                # and every capable model fills it in, but demanding six fields
                # from a 0.8B model buys nothing: it answers with fewer, or with
                # nothing at all, and a good idea is lost over its envelope.
                "required": ["question", "columns"],
            },
        }
    },
    "required": ["ideas"],
}

_SYSTEM = """\
You are a careful data analyst proposing analyses for a dataset you can only see \
through its card. Rank ideas by what a decision-maker would find most useful.

Rules:
- Only reference columns that appear in the card. Copy each name exactly,
  character for character. Never invent or adjust a column name.
- Prefer questions the data can actually answer, given the row count and the \
quality notes.
- Say what method you would use, concretely.
- Reply with a single JSON object: {"ideas": [...]}.\
"""


@dataclass(slots=True)
class Idea:
    """One proposed analysis, already checked against the card."""

    question: str
    rationale: str = ""
    method: str = ""
    columns: list[str] = field(default_factory=list)
    expected_artifact: str = "table"
    effort: str = "medium"
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "question": self.question,
            "rationale": self.rationale,
            "method": self.method,
            "columns": self.columns,
            "expected_artifact": self.expected_artifact,
            "effort": self.effort,
        }


@dataclass(slots=True)
class IdeationAgent(Agent):
    """Turns a card into ranked, column-validated analysis ideas."""

    role: str = "planner"

    def system_prompt(self) -> str:
        return _SYSTEM

    def propose(self, card: DatasetCard, *, limit: int = MAX_IDEAS) -> list[Idea]:
        """Ask for ideas and return only those that survive validation.

        A single mistyped column disqualifies an otherwise sound idea — models
        really do write ``ums5atz`` for ``umsatz`` — so if nothing survives, ask
        once more naming the offending columns. Small ``limit`` values make that
        far likelier, since there are fewer ideas for a good one to hide among.

        Raises:
            ProviderError: if nothing usable came back after the retry.
        """
        prompt = (
            f"Propose up to {limit} analyses for this dataset, best first. "
            "Use only the columns listed above."
        )
        payload = self.ask(card, prompt, IDEA_SCHEMA)
        ideas = validate_ideas(payload, card, limit=limit)
        if ideas:
            return ideas

        invented = unknown_columns(payload, card)
        retry = (
            f"{prompt}\n\nYour previous reply was rejected: "
            f"it referenced {', '.join(repr(c) for c in invented) or 'no valid columns'}, "
            f"which do not exist. The only columns are: "
            f"{', '.join(repr(c) for c in sorted(card.column_names()))}. "
            "Copy those names exactly."
        )
        second = self.ask(card, retry, IDEA_SCHEMA)
        ideas = validate_ideas(second, card, limit=limit)
        if not ideas:
            raise ProviderError(_why_no_ideas([payload, second], card))
        return ideas


def validate_ideas(
    payload: dict[str, Any] | list[Any], card: DatasetCard, *, limit: int = MAX_IDEAS
) -> list[Idea]:
    """Keep only well-formed ideas that reference real columns.

    Tolerates the shapes models actually return — a bare list, a ``{"ideas": …}``
    wrapper, or JSON encoded inside a string — because rejecting a good answer
    over its envelope is its own kind of failure.
    """
    raw = _unwrap(payload)
    known = card.column_names()
    out: list[Idea] = []

    for item in raw:
        if not isinstance(item, dict):
            continue
        question = _field(item, "question", "title", "name", "analysis")
        if not question:
            continue

        columns = _columns_of(item, known)
        # The check that earns its keep: an invented column disqualifies the idea.
        if not columns or any(column not in known for column in columns):
            continue

        out.append(
            Idea(
                question=question,
                rationale=_field(item, "rationale", "reasoning", "why"),
                method=_field(item, "method", "approach", "how"),
                columns=columns,
                expected_artifact=_one_of(item.get("expected_artifact"), _ARTIFACTS, "table"),
                effort=_one_of(item.get("effort"), _EFFORT, "medium"),
                rank=len(out) + 1,
            )
        )
        if len(out) >= limit:
            break
    return out


#: Keys other models put the column list under: gpt-oss writes `columns_used`.
_COLUMN_KEYS: Final = ("columns_used", "column_names", "variables", "features", "cols", "inputs")
#: Where a model that gave no list at all still names the columns it means.
_TEXT_KEYS: Final = (
    "question",
    "title",
    "name",
    "analysis",
    "description",
    "method",
    "rationale",
    "notes",
)


def _columns_of(item: dict[str, Any], known: set[str]) -> list[str]:
    """The columns an idea uses, wherever the model put them.

    The schema asks for ``columns``, and ``fields`` is read as its synonym; an
    idea that has either is taken as written, even when the list is empty. One
    that has neither has still said which columns it means: under another key
    (gpt-oss writes ``columns_used``), or failing that, as card columns named as
    whole words in its own text. Whatever the source, the caller's check for
    invented columns applies unchanged.
    """
    if "columns" in item or "fields" in item:
        return [str(c) for c in _as_list(item.get("columns") or item.get("fields"))]
    for key in _COLUMN_KEYS:
        listed = _as_list(item.get(key))
        if listed:
            return [str(c) for c in listed]
    text = " ".join(str(item.get(key) or "") for key in _TEXT_KEYS)
    return [c for c in sorted(known) if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text)]


def _why_no_ideas(payloads: list[dict[str, Any] | list[Any]], card: DatasetCard) -> str:
    """Name the actual problem: columns invented, or columns never named at all."""
    known = card.column_names()
    invented: list[str] = []
    missing = 0
    for payload in payloads:
        for name in unknown_columns(payload, card):
            if name not in invented:
                invented.append(name)
        missing += sum(
            1
            for item in _unwrap(payload)
            if isinstance(item, dict) and not _columns_of(item, known)
        )
    reasons = []
    if invented:
        reasons.append(f"invented columns: {', '.join(invented)}, which are not in the dataset")
    if missing:
        reasons.append("missing `columns`: suggestions that never say which columns they use")
    if not reasons:
        reasons.append("nothing in the reply was recognisable as an idea")
    return "the model proposed no usable ideas (" + "; ".join(reasons) + ")"


def _field(item: dict[str, Any], *names: str) -> str:
    """The first of several spellings a model might have used.

    Small models rename the fields they were given: ``name`` for ``question``,
    ``reasoning`` for ``rationale``. The schema asks for one spelling and the
    validator accepts the obvious synonyms, because discarding a usable idea
    over its key is a worse failure than reading it.
    """
    for name in names:
        value = item.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def unknown_columns(payload: dict[str, Any] | list[Any], card: DatasetCard) -> list[str]:
    """Column names the reply referenced that the card does not contain.

    Fed back to the model so a correction is possible, and shown to the user so
    a persistent failure is explicable rather than mysterious.
    """
    known = card.column_names()
    seen: list[str] = []
    for item in _unwrap(payload):
        if not isinstance(item, dict):
            continue
        for name in _columns_of(item, known):
            if name not in known and name not in seen:
                seen.append(name)
    return seen


def _unwrap(payload: dict[str, Any] | list[Any]) -> list[Any]:
    if isinstance(payload, list):
        return payload
    candidate = payload.get("ideas", payload)
    if isinstance(candidate, str):
        try:
            candidate = json.loads(candidate)
        except ValueError:
            return []
    if isinstance(candidate, dict):
        return [candidate]
    return candidate if isinstance(candidate, list) else []


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def _one_of(value: Any, allowed: tuple[str, ...], fallback: str) -> str:
    text = str(value or "").strip().lower()
    return text if text in allowed else fallback
