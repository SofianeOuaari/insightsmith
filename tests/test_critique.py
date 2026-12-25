"""The critic: what is measured, what is asked, and what the score means.

§8's checks are all arithmetic, and these tests hold them to that. Every case
builds a result that *should* be flagged and one that should not, because a
critic that flags everything is as useless as one that flags nothing.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import httpx
import polars as pl
import pytest

from insightsmith.agents.critic import CriticAgent
from insightsmith.config import load_config
from insightsmith.critique import (
    MIN_GROUP_ROWS,
    Caveat,
    Severity,
    Verdict,
    confidence_for,
    review,
    verdict_for,
)
from insightsmith.io.sniff import sniff
from insightsmith.llm.ollama import OllamaProvider
from insightsmith.llm.router import Router
from insightsmith.profiling import profile_with_sample

_OPEN: list[httpx.Client] = []


@pytest.fixture(autouse=True)
def _close_clients():
    yield
    while _OPEN:
        _OPEN.pop().close()


def _profile(tmp_path: Path, text: str, name: str = "data.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return profile_with_sample(sniff(path))


@pytest.fixture
def sales(tmp_path: Path):
    rows = "\n".join(f"r{i % 4},{i * 3}.0,{i}.5" for i in range(60))
    return _profile(tmp_path, f"region,revenue,margin\n{rows}\n")


def _codes(caveats: list[Caveat]) -> set[str]:
    return {caveat.code for caveat in caveats}


# --------------------------------------------------------------------------- #
# the measured checks
# --------------------------------------------------------------------------- #


def test_a_clean_answer_is_flagged_for_nothing(sales) -> None:
    """A critic that flags everything is as useless as one that flags nothing."""
    profile, _ = sales
    caveats = review(
        question="total revenue by region",
        code='result = df.group_by("region").agg(pl.col("revenue").sum())',
        profile=profile,
        frame=pl.DataFrame({"region": ["a", "b"], "revenue": [10.0, 20.0]}),
    )
    assert caveats == []


def test_a_sampled_source_says_the_answer_describes_the_sample(tmp_path: Path) -> None:
    """The gap this closes: a stride sample answered as though it were a census."""
    rows = "\n".join(f"r{i},{i}.0" for i in range(400))
    profile, _ = _profile(tmp_path, f"k,v\n{rows}\n")
    profile.estimated = True
    profile.sampled_rows = 200

    caveats = review(question="q", code='pl.col("v").sum()', profile=profile)

    found = next(c for c in caveats if c.code == "sampled-source")
    assert found.severity is Severity.SERIOUS
    assert "200" in found.message and "not the file" in found.message


def test_a_source_of_a_dozen_rows_is_not_a_population(tmp_path: Path) -> None:
    profile, _ = _profile(tmp_path, "k,v\n" + "\n".join(f"a,{i}" for i in range(12)) + "\n")
    caveats = review(question="q", code='pl.col("v").mean()', profile=profile)
    assert "small-source" in _codes(caveats)


def test_groups_of_three_are_called_out(sales) -> None:
    """§8: "is a group with n=3 being described as a trend"."""
    profile, _ = sales
    frame = pl.DataFrame({"region": ["a", "b", "c"], "n": [40, 38, 3], "revenue": [1.0, 2.0, 3.0]})

    caveats = review(question="q", code="x", profile=profile, frame=frame)

    found = next(c for c in caveats if c.code == "tiny-groups")
    assert "1 of 3 groups" in found.message
    assert str(MIN_GROUP_ROWS) in found.message


def test_a_healthy_count_column_is_left_alone(sales) -> None:
    profile, _ = sales
    frame = pl.DataFrame({"region": ["a", "b"], "n": [40, 38]})
    assert "tiny-groups" not in _codes(review(question="q", code="x", profile=profile, frame=frame))


def test_pearson_on_an_outliered_column_is_flagged(tmp_path: Path) -> None:
    """§8's named example, measured off the profile's own outlier counts."""
    body = "\n".join(f"{i},{i}" for i in range(200))
    profile, _ = _profile(tmp_path, f"a,b\n{body}\n900000,3\n900001,4\n900002,5\n")

    caveats = review(
        question="are a and b correlated",
        code='result = df.select(pl.corr("a", "b"))',
        profile=profile,
    )

    found = next(c for c in caveats if c.code == "correlation-outliers")
    assert found.severity is Severity.SERIOUS
    assert "spearman" in found.message


def test_spearman_is_the_answer_so_it_is_not_flagged(tmp_path: Path) -> None:
    body = "\n".join(f"{i},{i}" for i in range(200))
    profile, _ = _profile(tmp_path, f"a,b\n{body}\n900000,3\n900001,4\n900002,5\n")

    caveats = review(
        question="q",
        code='result = df.select(pl.corr("a", "b", method="spearman"))',
        profile=profile,
    )
    assert "correlation-outliers" not in _codes(caveats)


def _leveraged(tmp_path: Path, rows: list[tuple[float, float]]):
    """A profile and the source frame it came from, for the Pearson/Spearman check."""
    frame = pl.DataFrame({"x": [r[0] for r in rows], "y": [r[1] for r in rows]})
    path = tmp_path / "pairs.csv"
    frame.write_csv(path)
    profile, _ = profile_with_sample(sniff(path))
    return profile, frame


def test_three_rows_that_decide_pearson_are_flagged(tmp_path: Path) -> None:
    # FIXES Q1
    """0.1 % of the rows is below the outlier check's 1 %, and still moves Pearson."""
    rng = random.Random(0)  # noqa: S311 - reproducible test data, not a secret
    rows = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(1000)]
    profile, source = _leveraged(tmp_path, [*rows, (50.0, 50.0), (50.0, 50.0), (50.0, 50.0)])

    caveats = review(
        question="are x and y correlated?",
        code='result = df.select(pl.corr("x", "y"))',
        profile=profile,
        source=source,
    )

    found = next(c for c in caveats if c.code == "spearman-gap")
    assert found.severity is Severity.SERIOUS
    assert "x" in found.message and "y" in found.message


def test_a_clean_linear_pair_has_no_spearman_gap(tmp_path: Path) -> None:
    # FIXES Q1
    profile, source = _leveraged(tmp_path, [(float(i), 2.0 * i + 1) for i in range(200)])

    caveats = review(
        question="q", code='result = df.select(pl.corr("x", "y"))', profile=profile, source=source
    )
    assert "spearman-gap" not in _codes(caveats)


def test_code_that_also_computes_spearman_has_no_spearman_gap(tmp_path: Path) -> None:
    # FIXES Q1
    rng = random.Random(0)  # noqa: S311 - reproducible test data, not a secret
    rows = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(1000)]
    profile, source = _leveraged(tmp_path, [*rows, (50.0, 50.0), (50.0, 50.0), (50.0, 50.0)])

    code = (
        'result = df.select(pearson=pl.corr("x", "y"), '
        'spearman=pl.corr("x", "y", method="spearman"))'
    )
    caveats = review(question="q", code=code, profile=profile, source=source)
    assert "spearman-gap" not in _codes(caveats)


def test_the_critic_agent_passes_the_source_frame_on(tmp_path: Path) -> None:
    # FIXES Q1
    rng = random.Random(0)  # noqa: S311 - reproducible test data, not a secret
    rows = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(1000)]
    profile, source = _leveraged(tmp_path, [*rows, (50.0, 50.0), (50.0, 50.0), (50.0, 50.0)])
    agent, _ = _critic(tmp_path, _judgement(True))

    critique = agent.review(
        question="q",
        code='result = df.select(pl.corr("x", "y"))',
        profile=profile,
        frame=pl.DataFrame({"x": [0.7]}),
        source=source,
    )
    assert "spearman-gap" in {c.code for c in critique.caveats}


def test_a_mean_on_a_skewed_column_suggests_the_median(tmp_path: Path) -> None:
    body = "\n".join("1" for _ in range(200))
    profile, _ = _profile(tmp_path, f"v\n{body}\n50000\n60000\n70000\n")

    caveats = review(question="q", code='result = df["v"].mean()', profile=profile)

    found = next(c for c in caveats if c.code == "mean-on-skewed")
    assert "median" in found.message


@pytest.mark.parametrize(
    "code",
    [
        'result = df.select(pl.col("revenue").sum() / pl.len())',
        'result = df["revenue"].sum() / df.height',
        'result = df["revenue"].sum() / len(df)',
        'result = df.select(pl.col("revenue").sum() / pl.col("revenue").count())',
        'result = float(np.nanmean(df["revenue"].to_numpy()))',
        'result = float(np.average(df["revenue"].to_numpy()))',
        'result = df.to_pandas().groupby("region")["revenue"].agg(np.mean)',
        'result = df.to_pandas().groupby("region").agg({"revenue": "mean"})',
    ],
)
def test_a_mean_written_by_hand_on_a_skewed_column_is_flagged(tmp_path: Path, code: str) -> None:
    # FIXES Q14
    rows = "\n".join(f"r{i % 3},1" for i in range(200))
    profile, _ = _profile(tmp_path, f"region,revenue\n{rows}\nr0,50000\nr1,60000\nr2,70000\n")

    assert "mean-on-skewed" in _codes(review(question="q", code=code, profile=profile))


def test_a_mean_written_by_hand_on_a_symmetric_column_is_not(tmp_path: Path) -> None:
    # FIXES Q14
    rows = "\n".join(f"r{i % 3},{i % 10}" for i in range(200))
    profile, _ = _profile(tmp_path, f"region,revenue\n{rows}\n")
    code = 'result = df.select(pl.col("revenue").sum() / pl.len())'

    assert "mean-on-skewed" not in _codes(review(question="q", code=code, profile=profile))


def test_nulls_the_code_never_mentions_are_surfaced(tmp_path: Path) -> None:
    # Real column names on purpose: csv.Sniffer compares field lengths, so a
    # header of "k,v" over values of "a,1" gives it nothing to detect.
    rows = "\n".join(f"r{i % 3},{'' if i % 4 == 3 else i}" for i in range(60))
    profile, _ = _profile(tmp_path, f"region,revenue\n{rows}\n")

    caveats = review(question="q", code='result = df["revenue"].mean()', profile=profile)

    found = next(c for c in caveats if c.code == "unacknowledged-nulls")
    assert "denominator" in found.message


def test_code_that_handles_its_nulls_is_not_lectured(tmp_path: Path) -> None:
    # A blank in the first data row makes header detection ambiguous, so the
    # gaps start further down.
    rows = "\n".join(f"a,{'' if i % 4 == 3 else i}" for i in range(60))
    profile, _ = _profile(tmp_path, f"k,v\n{rows}\n")

    caveats = review(question="q", code='result = df.drop_nulls()["v"].mean()', profile=profile)
    assert "unacknowledged-nulls" not in _codes(caveats)


def test_pandas_null_handling_is_recognised(tmp_path: Path) -> None:
    # FIXES Q4
    rows = "\n".join(f"r{i % 3},{'' if i % 4 == 3 else i}" for i in range(60))
    profile, _ = _profile(tmp_path, f"region,satisfaction\n{rows}\n")

    code = "result = df.dropna(subset=['satisfaction'])['satisfaction'].mean()"
    assert "unacknowledged-nulls" not in _codes(review(question="q", code=code, profile=profile))


def _gappy(tmp_path: Path):
    """satisfaction is missing in 23 rows of 100; revenue is complete."""
    rows = "\n".join(f"r{i % 3},{i * 2},{'' if i % 100 >= 77 else i % 10}" for i in range(100))
    return _profile(tmp_path, f"region,revenue,satisfaction\n{rows}\n")


def test_nulls_filled_with_a_constant_are_flagged(tmp_path: Path) -> None:
    # FIXES Q2
    profile, _ = _gappy(tmp_path)
    code = 'result = df["satisfaction"].fill_null(0).mean()'

    found = next(
        c for c in review(question="q", code=code, profile=profile) if c.code == "imputed-nulls"
    )
    assert found.severity is Severity.SERIOUS
    assert "satisfaction" in found.message


def test_filling_with_a_strategy_is_not_a_constant(tmp_path: Path) -> None:
    # FIXES Q2
    profile, _ = _gappy(tmp_path)
    code = 'result = df["satisfaction"].fill_null(strategy="mean").mean()'
    assert "imputed-nulls" not in _codes(review(question="q", code=code, profile=profile))


def test_filling_a_column_with_no_nulls_is_harmless(tmp_path: Path) -> None:
    # FIXES Q2
    profile, _ = _gappy(tmp_path)
    code = 'result = df["revenue"].fill_null(0).mean()'
    assert "imputed-nulls" not in _codes(review(question="q", code=code, profile=profile))


@pytest.fixture
def notes(tmp_path: Path):
    """``notes`` is empty in 88 rows of 100, and no snippet below names it."""
    rows = "\n".join(f"{i % 3},{i % 10},{'' if i % 100 >= 12 else 'call back'}" for i in range(100))
    return _profile(tmp_path, f"a,satisfaction,notes\n{rows}\n")


def test_drop_nulls_over_the_whole_frame_is_flagged(notes) -> None:
    # FIXES Q3
    """It keeps every column, so the mostly-empty one decides which rows survive."""
    profile, _ = notes
    code = 'result = df.filter(pl.col("a") == 1).drop_nulls()["satisfaction"].mean()'

    found = next(
        c for c in review(question="q", code=code, profile=profile) if c.code == "whole-frame-drop"
    )
    assert found.severity is Severity.SERIOUS
    assert "notes" in found.message and "88%" in found.message


def test_drop_nulls_on_one_column_is_not_whole_frame(notes) -> None:
    # FIXES Q3
    profile, _ = notes
    code = 'result = df["satisfaction"].drop_nulls().mean()'
    assert "whole-frame-drop" not in _codes(review(question="q", code=code, profile=profile))


def test_drop_nulls_with_a_subset_is_not_whole_frame(notes) -> None:
    # FIXES Q3
    profile, _ = notes
    code = 'result = df.drop_nulls(subset=["satisfaction"])["satisfaction"].mean()'
    assert "whole-frame-drop" not in _codes(review(question="q", code=code, profile=profile))


def test_forty_p_values_in_one_table_is_a_multiple_comparison_problem(sales) -> None:
    """§8: "is a significant p-value the product of 40 untracked comparisons"."""
    profile, _ = sales
    frame = pl.DataFrame(
        {"group": [f"g{i}" for i in range(40)], "p_value": [0.01] * 3 + [0.5] * 37}
    )

    caveats = review(question="q", code="x", profile=profile, frame=frame)

    found = next(c for c in caveats if c.code == "multiple-comparisons")
    assert found.severity is Severity.SERIOUS
    assert "40 p-values" in found.message and "3 fall" in found.message


def test_a_division_by_zero_is_fatal_not_a_number(sales) -> None:
    profile, _ = sales
    frame = pl.DataFrame({"k": ["a"], "ratio": [float("inf")]})

    found = next(
        c
        for c in review(question="q", code="x", profile=profile, frame=frame)
        if c.code == "non-finite"
    )
    assert found.fatal


def test_a_scalar_nan_is_caught_too(sales) -> None:
    profile, _ = sales
    caveats = review(question="q", code="x", profile=profile, value=float("nan"))
    assert "non-finite" in _codes(caveats)


def test_a_trend_needs_more_than_two_points(sales) -> None:
    profile, _ = sales
    frame = pl.DataFrame({"month": [1, 2], "v": [1.0, 2.0]})

    caveats = review(
        question="what is the trend over time?", code="x", profile=profile, frame=frame
    )
    assert "short-trend" in _codes(caveats)


def test_a_column_named_n_does_not_match_every_snippet(tmp_path: Path) -> None:
    """`_named_in` uses the quotes Polars needs, or one-letter names match anything."""
    rows = "\n".join(f"{i},{i}" for i in range(60))
    profile, _ = _profile(tmp_path, f"n,other\n{rows}\n")

    caveats = review(question="q", code="result = df.mean()", profile=profile)
    assert "mean-on-skewed" not in _codes(caveats)


# --------------------------------------------------------------------------- #
# verdict and confidence
# --------------------------------------------------------------------------- #


def test_the_verdict_separates_a_wrong_answer_from_a_shaky_one() -> None:
    shaky = [Caveat("small-source", Severity.WARNING, "…")]
    broken = [Caveat("non-finite", Severity.SERIOUS, "…", fatal=True)]

    assert verdict_for([], None) is Verdict.SOUND
    assert verdict_for(shaky, True) is Verdict.QUALIFIED
    assert verdict_for(broken, True) is Verdict.UNSOUND
    assert verdict_for([], False) is Verdict.UNSOUND


def test_confidence_falls_monotonically_as_caveats_accumulate() -> None:
    note = Caveat("a", Severity.NOTE, "…")
    warning = Caveat("b", Severity.WARNING, "…")
    serious = Caveat("c", Severity.SERIOUS, "…")

    assert confidence_for([], True) == 1.0
    scores = [
        confidence_for([note], True),
        confidence_for([warning], True),
        confidence_for([serious], True),
        confidence_for([note, warning, serious], True),
    ]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_answering_a_different_question_costs_more_than_any_caveat() -> None:
    serious = [Caveat("c", Severity.SERIOUS, "…")]
    assert confidence_for([], False) < confidence_for(serious, True)


def test_confidence_is_reproducible() -> None:
    """It is a derived index, not an opinion — the same inputs must score alike."""
    caveats = [Caveat("a", Severity.WARNING, "…"), Caveat("b", Severity.NOTE, "…")]
    assert confidence_for(caveats, True) == confidence_for(list(caveats), True)


# --------------------------------------------------------------------------- #
# the one judgement that is asked rather than measured
# --------------------------------------------------------------------------- #


def _critic(tmp_path: Path, *replies: str) -> tuple[CriticAgent, list[str]]:
    prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "show" in str(request.url):
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"q.context_length": 8192}},
            )
        prompts.append(request.content.decode())
        text = replies[min(len(prompts) - 1, len(replies) - 1)] if replies else "{}"
        return httpx.Response(
            200, json={"model": "m", "message": {"role": "assistant", "content": text}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    _OPEN.append(client)
    config = tmp_path / "critic.toml"
    config.write_text('[roles]\ncritic = "ollama/test"\n', encoding="utf-8")
    router = Router(config=load_config(config, environ={}))
    router._providers["ollama"] = OllamaProvider(client=client)
    return CriticAgent(router=router), prompts


def _judgement(answered: bool, reason: str = "") -> str:
    return json.dumps({"answers_the_question": answered, "reason": reason})


def test_the_critic_never_sees_a_result_row(tmp_path: Path, sales) -> None:
    """A result can be `df.head(20)`, which is raw data. Only its shape may go."""
    profile, _ = sales
    frame = pl.DataFrame({"customer": ["Ada Lovelace", "Alan Turing"], "spend": [120.0, 80.0]})
    agent, prompts = _critic(tmp_path, _judgement(True))

    agent.review(
        question="who spent most?", code="result = df.head(2)", profile=profile, frame=frame
    )

    body = "\n".join(prompts)
    for leaked in ("Ada Lovelace", "Alan Turing", "120"):
        assert leaked not in body, f"{leaked} reached the critic"
    assert "customer" in body and "2 row(s)" in body


def test_a_result_that_answers_something_else_is_unsound(tmp_path: Path, sales) -> None:
    profile, _ = sales
    agent, _ = _critic(tmp_path, _judgement(False, "it totals revenue; the question asked a rate"))

    critique = agent.review(
        question="what is the revenue growth rate?",
        code='result = df["revenue"].sum()',
        profile=profile,
        value=1234.0,
    )

    assert critique.verdict is Verdict.UNSOUND
    assert critique.caveats[0].code == "wrong-question"
    assert "rate" in critique.caveats[0].message
    assert critique.confidence < 0.3


def test_an_unreachable_critic_does_not_become_approval(tmp_path: Path, sales) -> None:
    """Silence is not a verdict of "fine" — the measured caveats still stand."""
    profile, _ = sales
    agent, _ = _critic(tmp_path, "not json at all")
    profile.estimated = True
    profile.sampled_rows = 10

    critique = agent.review(question="q", code="x", profile=profile)

    assert critique.answered is None
    assert "sampled-source" in {caveat.code for caveat in critique.caveats}
    assert critique.verdict is Verdict.QUALIFIED


def test_the_model_can_be_left_out_entirely(tmp_path: Path, sales) -> None:
    profile, _ = sales
    agent, prompts = _critic(tmp_path, _judgement(True))
    agent.consult_model = False

    critique = agent.review(question="q", code="x", profile=profile)

    assert prompts == [], "no model should have been consulted"
    assert critique.verdict is Verdict.SOUND
    assert critique.confidence == 1.0


def test_caveat_prose_agrees_in_number(tmp_path: Path) -> None:
    """These sentences are the deliverable, so they have to read as English."""
    body = "\n".join(f"{i},{i}" for i in range(200))
    spikes = "\n".join(f"{900000 + i},{900000 + i}" for i in range(3))
    profile, _ = _profile(tmp_path, f"alpha,beta\n{body}\n{spikes}\n")

    found = next(
        c
        for c in review(question="q", code='df.select(pl.corr("alpha", "beta"))', profile=profile)
        if c.code == "correlation-outliers"
    )
    assert "alpha and beta carry outliers" in found.message


def test_a_count_that_has_been_through_arithmetic_is_still_a_count(sales) -> None:
    """Observed in the wild: a model divided by `n.sqrt()` and kept the name `n`.

    The column then held 1.41 and 1.73 as a float, and the one check meant to
    catch groups of two and three walked straight past it.
    """
    import math

    profile, _ = sales
    frame = pl.DataFrame(
        {
            "Type": ["a", "b", "c"],
            "n": [1.0, math.sqrt(2), math.sqrt(3)],
            "mean": [30.0, 77.5, 45.6],
        }
    )

    caveats = review(question="q", code="x", profile=profile, frame=frame)
    assert "tiny-groups" in _codes(caveats)


def test_size_is_too_ambiguous_to_read_as_a_row_count(sales) -> None:
    """A caveat about "fewer than 5 rows" over a column of megabytes is worse
    than no caveat at all."""
    profile, _ = sales
    frame = pl.DataFrame({"file": ["a", "b"], "size": [2.3, 4.1]})

    assert "tiny-groups" not in _codes(review(question="q", code="x", profile=profile, frame=frame))


# --------------------------------------------------------------------------- #
# the wrong-question case that does not need a model
# --------------------------------------------------------------------------- #


@pytest.fixture
def yearly(tmp_path: Path):
    rows = "\n".join(f"{2015 + i % 6},firm{i % 3},{i * 2},{i}" for i in range(60))
    return _profile(tmp_path, f"Year,Firm_Name,Compliance_Violations,High_Risk_Cases\n{rows}\n")


def test_a_breakdown_answered_with_one_number_is_caught(yearly) -> None:
    """Seven of these in one sweep, and the model called every verdict "sound".

    "per year" against a table with a Year column wants a row per year; one
    figure is a different question's answer.
    """
    profile, _ = yearly
    caveats = review(
        question="What is the average number of compliance violations per year?",
        code='result = df.select(pl.col("Compliance_Violations").mean())',
        profile=profile,
        frame=pl.DataFrame({"avg": [12.3]}),
    )

    found = next(c for c in caveats if c.code == "ungrouped-result")
    assert found.severity is Severity.SERIOUS
    assert "Year" in found.message


def test_an_actual_breakdown_is_not_flagged(yearly) -> None:
    profile, _ = yearly
    frame = pl.DataFrame({"Year": [2020, 2021, 2022], "avg": [1.0, 2.0, 3.0]})

    caveats = review(question="violations per year?", code="x", profile=profile, frame=frame)
    assert "ungrouped-result" not in _codes(caveats)


def test_a_rate_is_not_mistaken_for_a_breakdown(yearly) -> None:
    """ "per customer" is a rate when nothing called customer exists to group by."""
    profile, _ = yearly
    caveats = review(
        question="What is the average revenue per customer?",
        code="x",
        profile=profile,
        frame=pl.DataFrame({"avg": [12.3]}),
    )
    assert "ungrouped-result" not in _codes(caveats)


def test_by_a_measure_is_a_ranking_not_a_breakdown(sales) -> None:
    # FIXES Q4
    """ "largest by revenue" orders the regions; one row is the right answer."""
    profile, _ = sales
    caveats = review(
        question="Which region is the largest by revenue?",
        code='result = df.group_by("region").agg(pl.col("revenue").sum()).top_k(1, by="revenue")',
        profile=profile,
        frame=pl.DataFrame({"region": ["r3"], "revenue": [1500.0]}),
    )
    assert "ungrouped-result" not in _codes(caveats)


def test_by_a_category_is_still_a_breakdown(sales) -> None:
    # FIXES Q4
    profile, _ = sales
    caveats = review(
        question="Average revenue by region",
        code='result = df["revenue"].mean()',
        profile=profile,
        value=88.5,
    )
    assert "ungrouped-result" in _codes(caveats)


def test_which_column_by_that_column_is_one_row_by_design(sales) -> None:
    # FIXES Q4
    profile, _ = sales
    caveats = review(
        question="Which region has the highest margin by region?",
        code="x",
        profile=profile,
        frame=pl.DataFrame({"region": ["r3"], "margin": [59.5]}),
    )
    assert "ungrouped-result" not in _codes(caveats)


def test_a_year_column_is_still_a_breakdown_though_it_is_a_number(yearly) -> None:
    # FIXES Q4
    """Whole-number periods group rows; they are not measures."""
    profile, _ = yearly
    caveats = review(
        question="What is the average number of compliance violations by year?",
        code="x",
        profile=profile,
        value=12.3,
    )
    assert "ungrouped-result" in _codes(caveats)


def test_a_question_with_no_grouping_word_is_left_alone(yearly) -> None:
    profile, _ = yearly
    caveats = review(
        question="What is the total number of violations?",
        code="x",
        profile=profile,
        frame=pl.DataFrame({"total": [99.0]}),
    )
    assert "ungrouped-result" not in _codes(caveats)


def test_a_measured_wrong_question_overrules_a_model_that_says_otherwise(
    tmp_path: Path, yearly
) -> None:
    """Arithmetic settles it; the model's opinion does not get to overrule."""
    profile, _ = yearly
    agent, _ = _critic(tmp_path, _judgement(True, "looks fine to me"))

    critique = agent.review(
        question="average compliance violations per year?",
        code='result = df.select(pl.col("Compliance_Violations").mean())',
        profile=profile,
        frame=pl.DataFrame({"avg": [12.3]}),
    )

    assert critique.answered is False
    assert critique.verdict is Verdict.UNSOUND
    assert "ungrouped-result" in {c.code for c in critique.caveats}
    assert "wrong-question" not in {c.code for c in critique.caveats}, "no duplicate finding"


def test_groups_with_no_spread_are_groups_of_one(sales) -> None:
    """Seen live: three occupations had std of 0 or null and the verdict was sound.

    `tiny-groups` needs a count column and a breakdown rarely carries one. A
    standard deviation says the same thing from the other side.
    """
    profile, _ = sales
    frame = pl.DataFrame(
        {
            "Occupation": ["Doctor", "Sales Representative", "Manager", "Engineer"],
            "mean_quality": [6.648, 4.0, 7.0, 8.413],
            "std_quality": [0.758, 0.0, None, 0.754],
        }
    )

    found = next(
        c
        for c in review(question="q", code="x", profile=profile, frame=frame)
        if c.code == "singleton-groups"
    )
    assert "2 of 4 groups" in found.message


def test_a_healthy_spread_is_not_flagged(sales) -> None:
    profile, _ = sales
    frame = pl.DataFrame({"k": ["a", "b"], "std_x": [1.2, 0.9]})

    assert "singleton-groups" not in _codes(
        review(question="q", code="x", profile=profile, frame=frame)
    )


def test_a_column_that_is_not_a_spread_is_left_alone(sales) -> None:
    """ "standard" in a name does not make it a standard deviation."""
    profile, _ = sales
    frame = pl.DataFrame({"k": ["a", "b"], "mean": [0.0, 1.0]})

    assert "singleton-groups" not in _codes(
        review(question="q", code="x", profile=profile, frame=frame)
    )


def test_a_result_of_nothing_but_nulls_is_not_an_answer(sales) -> None:
    """Observed live: five departments, five nulls, verdict sound.

    `pl.col("wait_minutes").mean()` over a text column returns null per group
    rather than raising, so the snippet reports success and nothing downstream
    questions it.
    """
    profile, _ = sales
    frame = pl.DataFrame(
        {"department": ["Cardiology", "Oncology"], "average_wait": [None, None]},
        schema={"department": pl.String, "average_wait": pl.String},
    )

    found = next(
        c
        for c in review(question="q", code="x", profile=profile, frame=frame)
        if c.code == "empty-result"
    )
    assert found.fatal
    assert "average_wait" in found.message


def test_a_partly_null_column_is_left_alone(sales) -> None:
    """Missing values are ordinary; a column of nothing but them is not."""
    profile, _ = sales
    frame = pl.DataFrame({"k": ["a", "b"], "v": [1.0, None]})

    assert "empty-result" not in _codes(
        review(question="q", code="x", profile=profile, frame=frame)
    )


def test_listing_the_rows_where_a_column_is_missing_is_not_empty(sales) -> None:
    # FIXES Q4
    """The blank column is the point of the answer, not a failed aggregate."""
    profile, _ = sales
    frame = pl.DataFrame(
        {"order_id": [100007, 100219], "satisfaction": pl.Series([None, None], dtype=pl.Float64)}
    )
    for code in (
        'result = df.filter(pl.col("satisfaction").is_null()).select("order_id", "satisfaction")',
        "result = df[df['satisfaction'].isna()][['order_id', 'satisfaction']]",
        'result = df[df["satisfaction"].isnull()][["order_id", "satisfaction"]]',
    ):
        assert "empty-result" not in _codes(
            review(question="q", code=code, profile=profile, frame=frame)
        ), code


def test_an_aggregate_of_text_is_still_empty(sales) -> None:
    # FIXES Q4
    profile, _ = sales
    frame = pl.DataFrame(
        {"region": ["a", "b"], "text_col": pl.Series([None, None], dtype=pl.String)}
    )
    code = 'result = df.group_by("region").agg(pl.col("text_col").mean())'
    assert "empty-result" in _codes(review(question="q", code=code, profile=profile, frame=frame))


def test_an_empty_result_sends_the_snippet_back(tmp_path: Path, sales) -> None:
    """It is the coder's to fix: the cast it forgot is what emptied the column."""
    profile, _ = sales
    agent, _ = _critic(tmp_path, _judgement(True, "looks fine"))
    frame = pl.DataFrame(
        {"department": ["A", "B"], "avg": [None, None]},
        schema={"department": pl.String, "avg": pl.String},
    )

    critique = agent.review(question="average wait?", code="x", profile=profile, frame=frame)

    assert critique.answered is False, "a model calling it sound must not stand"
    assert critique.verdict is Verdict.UNSOUND
    assert "empty-result" in {c.code for c in critique.caveats}
