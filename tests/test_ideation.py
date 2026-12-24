"""Ideation: the column check that kills most hallucination."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from insightsmith.agents.ideation import IDEA_SCHEMA, IdeationAgent, unknown_columns, validate_ideas
from insightsmith.config import load_config
from insightsmith.errors import ProviderError
from insightsmith.io.sniff import sniff
from insightsmith.llm.ollama import OllamaProvider
from insightsmith.llm.router import Router
from insightsmith.profiling import profile_with_sample
from insightsmith.profiling.card import build_card

_OPEN: list[httpx.Client] = []


@pytest.fixture(autouse=True)
def _close_clients():
    yield
    while _OPEN:
        _OPEN.pop().close()


@pytest.fixture
def card(samples: dict[str, Path]):
    result, sample = profile_with_sample(sniff(samples["csv"]))
    return build_card(result, sample)


def _agent(tmp_path: Path, reply: str) -> IdeationAgent:
    """An agent wired to a model that always answers `reply`."""
    show = {"capabilities": ["completion"], "model_info": {"q.context_length": 8192}}

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=show)
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": reply}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    _OPEN.append(client)
    config_path = tmp_path / "config.toml"
    config_path.write_text('[roles]\nplanner = "ollama/test"\n', encoding="utf-8")
    router = Router(config=load_config(config_path, environ={}))
    router._providers["ollama"] = OllamaProvider(client=client)
    return IdeationAgent(router=router)


def _idea(**overrides: Any) -> dict[str, Any]:
    base = {
        "question": "Which region earns most?",
        "rationale": "revenue varies by region",
        "method": "group by region, sum revenue",
        "columns": ["region", "revenue"],
        "expected_artifact": "chart",
        "effort": "low",
    }
    return {**base, **overrides}


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


def test_valid_ideas_are_kept_and_ranked(card) -> None:
    ideas = validate_ideas({"ideas": [_idea(), _idea(question="Trend over units?")]}, card)
    assert [idea.rank for idea in ideas] == [1, 2]
    assert ideas[0].expected_artifact == "chart"


def test_an_invented_column_disqualifies_the_idea(card) -> None:
    """The check §6 calls cheap validation that kills most hallucination."""
    payload = {
        "ideas": [
            _idea(columns=["customer_lifetime_value"]),
            _idea(question="real one", columns=["region"]),
        ]
    }
    ideas = validate_ideas(payload, card)
    assert len(ideas) == 1
    assert ideas[0].question == "real one"


def test_a_partially_invented_column_list_is_also_rejected(card) -> None:
    ideas = validate_ideas({"ideas": [_idea(columns=["region", "not_a_column"])]}, card)
    assert ideas == []


def test_ideas_without_columns_are_rejected(card) -> None:
    assert validate_ideas({"ideas": [_idea(columns=[])]}, card) == []


def test_ideas_without_a_question_are_rejected(card) -> None:
    assert validate_ideas({"ideas": [_idea(question="  ")]}, card) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"ideas": [_idea()]},
        [_idea()],
        {"ideas": '[{"question": "Which region earns most?", "columns": ["region"]}]'},
    ],
    ids=["wrapped", "bare-list", "json-in-a-string"],
)
def test_the_envelope_models_actually_return_is_tolerated(payload, card) -> None:
    """Rejecting a good answer over its wrapper is its own kind of failure."""
    assert validate_ideas(payload, card)


def test_unknown_enum_values_fall_back_rather_than_dropping_the_idea(card) -> None:
    ideas = validate_ideas(
        {"ideas": [_idea(expected_artifact="interpretive dance", effort="enormous")]}, card
    )
    assert ideas[0].expected_artifact == "table"
    assert ideas[0].effort == "medium"


def test_the_limit_is_honoured(card) -> None:
    payload = {"ideas": [_idea(question=f"q{i}") for i in range(20)]}
    assert len(validate_ideas(payload, card, limit=3)) == 3


def test_junk_yields_nothing(card) -> None:
    assert validate_ideas({"ideas": ["a string", 42, None]}, card) == []


# --------------------------------------------------------------------------- #
# the agent
# --------------------------------------------------------------------------- #


def test_agent_returns_validated_ideas(tmp_path: Path, card) -> None:
    reply = '{"ideas": [{"question": "Which region earns most?", "rationale": "r", '
    reply += '"method": "group by", "columns": ["region", "revenue"], '
    reply += '"expected_artifact": "chart", "effort": "low"}]}'
    ideas = _agent(tmp_path, reply).propose(card)
    assert len(ideas) == 1
    assert ideas[0].columns == ["region", "revenue"]


def test_agent_survives_a_fenced_reply(tmp_path: Path, card) -> None:
    reply = (
        'Sure!\n```json\n{"ideas": [{"question": "Q", "columns": ["region"], '
        '"method": "m", "rationale": "r", "expected_artifact": "table", "effort": "low"}]}\n```'
    )
    assert _agent(tmp_path, reply).propose(card)


def test_agent_fails_honestly_when_every_idea_is_hallucinated(tmp_path: Path, card) -> None:
    reply = '{"ideas": [{"question": "Q", "columns": ["invented"], "method": "m", '
    reply += '"rationale": "r", "expected_artifact": "table", "effort": "low"}]}'
    with pytest.raises(ProviderError, match="not in the dataset"):
        _agent(tmp_path, reply).propose(card)


def test_the_agent_sends_the_card_and_never_the_rows(tmp_path: Path, samples) -> None:
    """The guarantee that makes local_only meaningful: no raw records on the wire."""
    sent: list[str] = []
    show = {"capabilities": ["completion"], "model_info": {"q.context_length": 8192}}

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=show)
        sent.append(request.content.decode())
        body = '{"ideas": [{"question": "Q", "columns": ["region"], "method": "m", '
        body += '"rationale": "r", "expected_artifact": "table", "effort": "low"}]}'
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": body}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    _OPEN.append(client)

    people = tmp_path / "people.csv"
    people.write_text(
        "customer_name,email,region,spend\n"
        "Ada Lovelace,ada@example.com,north,120\n"
        "Alan Turing,alan@example.com,south,80\n",
        encoding="utf-8",
    )
    result, sample = profile_with_sample(sniff(people))
    built = build_card(result, sample)

    config_path = tmp_path / "config.toml"
    config_path.write_text('[roles]\nplanner = "ollama/test"\n', encoding="utf-8")
    router = Router(config=load_config(config_path, environ={}))
    router._providers["ollama"] = OllamaProvider(client=client)
    IdeationAgent(router=router).propose(built)

    payload = "\n".join(sent)
    assert payload, "nothing was sent"
    for leaked in ("Ada Lovelace", "ada@example.com", "Alan Turing"):
        assert leaked not in payload, f"{leaked} was sent to the model"


def _two_reply_agent(tmp_path: Path, first: str, second: str):
    """A model that answers `first`, then `second` on the follow-up."""
    show = {"capabilities": ["completion"], "model_info": {"q.context_length": 8192}}
    replies = [first, second]
    prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(200, json=show)
        prompts.append(request.content.decode())
        text = replies.pop(0) if replies else second
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": text}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    _OPEN.append(client)
    config_path = tmp_path / "config.toml"
    config_path.write_text('[roles]\nplanner = "ollama/test"\n', encoding="utf-8")
    router = Router(config=load_config(config_path, environ={}))
    router._providers["ollama"] = OllamaProvider(client=client)
    return IdeationAgent(router=router), prompts


def _reply(columns: list[str]) -> str:
    return json.dumps(
        {
            "ideas": [
                {
                    "question": "Q",
                    "rationale": "r",
                    "method": "m",
                    "columns": columns,
                    "expected_artifact": "table",
                    "effort": "low",
                }
            ]
        }
    )


def test_unknown_columns_lists_what_was_invented(card) -> None:
    payload = {"ideas": [{"question": "Q", "columns": ["region", "ums5atz", "nope"]}]}
    assert unknown_columns(payload, card) == ["ums5atz", "nope"]


def test_a_mistyped_column_gets_one_corrective_retry(tmp_path: Path, card) -> None:
    """Models really do write `ums5atz` for `umsatz`; one nudge usually fixes it."""
    agent, prompts = _two_reply_agent(tmp_path, _reply(["reg1on"]), _reply(["region"]))
    ideas = agent.propose(card, limit=3)
    assert len(ideas) == 1
    assert ideas[0].columns == ["region"]
    assert len(prompts) == 2, "expected exactly one retry"
    assert "reg1on" in prompts[1], "the retry must name the offending column"
    assert "'region'" in prompts[1], "the retry must list the real columns"


def test_a_good_first_answer_is_not_retried(tmp_path: Path, card) -> None:
    agent, prompts = _two_reply_agent(tmp_path, _reply(["region"]), _reply(["region"]))
    assert agent.propose(card, limit=3)
    assert len(prompts) == 1, "a valid reply must not trigger a second call"


def test_a_persistently_wrong_model_fails_with_the_names_it_used(tmp_path: Path, card) -> None:
    agent, _ = _two_reply_agent(tmp_path, _reply(["bogus"]), _reply(["still_bogus"]))
    with pytest.raises(ProviderError, match="bogus"):
        agent.propose(card, limit=3)


def test_the_schema_asks_for_what_validation_enforces() -> None:
    """Demanding six fields from a 0.8B model loses good ideas over their envelope.

    `validate_ideas` has always defaulted rationale, method, artifact and effort,
    so requiring them in the schema asked for work nothing checked.
    """
    required = IDEA_SCHEMA["properties"]["ideas"]["items"]["required"]

    assert set(required) == {"question", "columns"}


def test_a_renamed_field_is_still_read(card) -> None:
    """Small models rename what they are given: `name` for `question`."""
    payload = {
        "ideas": [
            {
                "name": "Total revenue by region",
                "columns": ["region"],
                "reasoning": "shows where sales concentrate",
            }
        ]
    }

    ideas = validate_ideas(payload, card)

    assert len(ideas) == 1
    assert ideas[0].question == "Total revenue by region"
    assert ideas[0].rationale == "shows where sales concentrate"


def test_a_renamed_field_does_not_weaken_column_validation(card) -> None:
    """Reading a synonym must not become an excuse to accept an invented column."""
    payload = {"ideas": [{"name": "x", "fields": ["Fabricated Column"]}]}

    assert validate_ideas(payload, card) == []


#: A real gpt-oss:20b reply, trimmed: columns under `columns_used`, or only in prose.
_GPT_OSS_IDEAS = {
    "ideas": [
        {
            "columns_used": ["product", "region", "segment", "revenue", "order_id"],
            "title": "Revenue by Product, Region, and Segment",
            "description": "Identify which product-region-segment combinations generate the most "
            "revenue.",
            "method": "groupby product, region, segment; aggregate sum(revenue)",
        },
        {
            "title": "Churn drivers",
            "description": "Logistic regression of churned on discount and shipping_days.",
            "method": "fit LogisticRegression; report coefficients",
        },
    ]
}


@pytest.fixture
def orders_card(tmp_path: Path):
    path = tmp_path / "orders.csv"
    path.write_text(
        "order_id,product,region,segment,revenue,discount,shipping_days,churned\n"
        "1,a,north,smb,10.0,0.1,3,false\n"
        "2,b,south,ent,20.0,0.0,5,true\n"
        "3,a,east,smb,15.0,0.2,2,false\n",
        encoding="utf-8",
    )
    result, sample = profile_with_sample(sniff(path))
    return build_card(result, sample)


def test_ideas_name_their_columns_under_other_keys_too(orders_card) -> None:
    """# FIXES B2: gpt-oss writes `columns_used`, or names the columns only in its text."""
    ideas = validate_ideas(_GPT_OSS_IDEAS, orders_card)

    assert len(ideas) == 2
    assert ideas[0].columns == ["product", "region", "segment", "revenue", "order_id"]
    assert ideas[1].columns == ["churned", "discount", "shipping_days"]


def test_a_synonym_does_not_let_an_invented_column_through(orders_card) -> None:
    """# FIXES B2: the unknown-column check applies whatever key the list came under."""
    payload = {"ideas": [{"title": "Margin", "columns_used": ["revenue", "margin_pct"]}]}

    assert validate_ideas(payload, orders_card) == []


def test_ideas_that_never_say_their_columns_fail_with_that_reason(tmp_path: Path, card) -> None:
    """# FIXES B2: "it asked for: nothing recognisable" named no problem at all."""
    reply = json.dumps({"ideas": [{"title": "Something vague", "description": "look around"}]})

    with pytest.raises(ProviderError, match="missing `columns`"):
        _agent(tmp_path, reply).propose(card)
