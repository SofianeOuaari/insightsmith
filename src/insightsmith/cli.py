"""The ``ismith`` command line."""

from __future__ import annotations

import dataclasses
import json
import platform
import shutil
import sys
from collections.abc import Callable
from enum import Enum
from functools import cache, partial
from pathlib import Path
from typing import Annotated, Any, Final, NoReturn

import typer
from polars.exceptions import PolarsError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from insightsmith import __version__, repl
from insightsmith.agents.coder import Answer, CoderAgent
from insightsmith.agents.critic import CriticAgent
from insightsmith.agents.ideation import MAX_IDEAS, Idea, IdeationAgent
from insightsmith.agents.narrator import NarratorAgent, readable
from insightsmith.config import DEFAULT_CONFIG_PATH, Config, ensure_config, load_config
from insightsmith.critique import Critique, Verdict
from insightsmith.engine import Engine
from insightsmith.errors import InsightsmithError, IsolationError, ProviderError
from insightsmith.execution.isolation import Isolation, required_message, unavailable_reason
from insightsmith.hardware.accel import Accelerator, detect_accelerators, detect_installed_models
from insightsmith.hardware.probe import SystemInfo, probe_system, run_command, stream_command
from insightsmith.hardware.recommend import (
    DEFAULT_CONTEXT,
    Fit,
    Placement,
    Recommendation,
    fit_configured,
    free_memory_gb,
    load_catalog,
    recommend,
    spec_from_ollama,
)
from insightsmith.io.sniff import CONFIDENCE_THRESHOLD, Compression, SourceSpec, sniff
from insightsmith.llm.ollama import OllamaProvider
from insightsmith.llm.registry import split_model
from insightsmith.llm.router import Router
from insightsmith.profiling import ColumnProfile, Profile, profile_with_sample
from insightsmith.profiling.card import build_card
from insightsmith.profiling.quality import Severity
from insightsmith.report import Finding, Report, render_html, render_markdown, render_notebook
from insightsmith.session import SessionState
from insightsmith.viz.draw import draw

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=(
        "An agentic data consultant that runs on your own machine. It profiles a data "
        "file, answers questions by writing and running code, checks the statistics, "
        "and forges a report."
    ),
)
console = Console()
errors = Console(stderr=True)

#: The shape of every ``--json`` output, documented in the README. Raised only
#: when a field is removed, renamed or changes meaning; adding one keeps it.
JSON_SCHEMA_VERSION: Final = 1


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
) -> None:
    if version:
        console.print(f"insightsmith {__version__}")
        raise typer.Exit


@app.command()
def look(
    path: Annotated[Path, typer.Argument(help="Data file to inspect.")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the profile as JSON instead of tables.")
    ] = False,
    ideas: Annotated[
        bool, typer.Option("--ideas", help="Ask a model for ranked analysis ideas.")
    ] = False,
    max_ideas: Annotated[
        int | None,
        typer.Option(
            "--max-ideas",
            "-n",
            min=1,
            help=f"How many ideas to ask for (default {MAX_IDEAS}). Implies --ideas.",
        ),
    ] = None,
    show_card: Annotated[
        bool, typer.Option("--card", help="Print the dataset card a model would see.")
    ] = False,
) -> None:
    """Detect a file's real format, then profile it."""
    spec = None
    try:
        spec = sniff(path)
        result, sample = profile_with_sample(spec)
    except (InsightsmithError, OSError) as exc:
        _fail(exc)
    except PolarsError as exc:
        # The format was detected but the content does not parse. Surface what we
        # assumed, since a wrong guess is the likeliest cause.
        hint = ""
        if spec is not None:
            hint = f" (read as {spec.format.value}, {spec.confidence:.0%} confidence)"
        _fail(f"could not parse {path}{hint}: {_first_line(exc)}")

    # Asking for a count is asking for ideas; requiring both flags would only
    # let --max-ideas be silently ignored. None, not the default count, is what
    # says no count was given: `-n 8` asks for eight.
    wants_ideas = ideas or max_ideas is not None
    card = build_card(result, sample) if (wants_ideas or show_card) else None
    proposals: list[Idea] = []
    if wants_ideas and card is not None:
        try:
            proposals = IdeationAgent(router=Router()).propose(card, limit=max_ideas or MAX_IDEAS)
        except InsightsmithError as exc:
            _fail(exc)

    if as_json:
        payload: dict[str, Any] = {"schema_version": JSON_SCHEMA_VERSION, **_as_dict(result)}
        if card is not None:
            payload["card"] = card.to_dict()
            payload["card_hash"] = card.hash
        if wants_ideas:
            payload["ideas"] = [idea.to_dict() for idea in proposals]
        console.print_json(json.dumps(payload, default=str))
        return

    _render(result)
    if show_card and card is not None:
        console.print(
            Panel(
                card.to_json(indent=2),
                title=f"dataset card — {card.size_bytes:,} bytes, hash {card.hash}",
                expand=False,
            )
        )
    if wants_ideas:
        console.print(_ideas_table(proposals))


def _ideas_table(proposals: list[Idea]) -> Table:
    table = Table(title="analysis ideas", header_style="bold")
    table.add_column("#", justify="right")
    table.add_column("question")
    table.add_column("method")
    table.add_column("columns")
    table.add_column("effort")
    for idea in proposals:
        table.add_row(
            str(idea.rank),
            idea.question,
            idea.method,
            ", ".join(idea.columns),
            idea.effort,
        )
    return table


@app.command()
def ask(
    path: Annotated[Path, typer.Argument(help="Data file to query.")],
    question: Annotated[str, typer.Argument(help="What you want to know.")],
    approve: Annotated[
        bool,
        typer.Option("--approve", help="Show the generated code and ask before running it."),
    ] = False,
    show_code: Annotated[
        bool, typer.Option("--code/--no-code", help="Print the code that produced the answer.")
    ] = True,
    guide: Annotated[
        bool,
        typer.Option(
            "--guide/--no-guide",
            help="Give the coder Polars reference retrieved from the bundled guide.",
        ),
    ] = True,
    critique: Annotated[
        bool,
        typer.Option(
            "--critique/--no-critique",
            help="Check the answer for statistical caveats before reporting it.",
        ),
    ] = True,
    recipes: Annotated[
        bool,
        typer.Option(
            "--recipes/--no-recipes",
            help="Show the coder a worked answer to a question of the same shape.",
        ),
    ] = True,
    engine: Annotated[
        Engine | None,
        typer.Option("--engine", help="Dataframe API the generated code is written against."),
    ] = None,
    narrate: Annotated[
        bool,
        typer.Option("--narrate/--no-narrate", help="Say what the result means, in words."),
    ] = True,
    chart: Annotated[
        bool, typer.Option("--chart", help="Draw the answer and save it as a figure.")
    ] = False,
    out: Annotated[Path, typer.Option("--out", help="Directory for saved figures.")] = Path(
        "insightsmith-out"
    ),
    dark: Annotated[bool, typer.Option("--dark", help="Render on a dark surface.")] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the answer as JSON instead of tables.")
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Load the model even when it does not fit in free memory."),
    ] = False,
) -> None:
    """Answer a question by writing and running code against the data."""
    spec = None
    try:
        spec = sniff(path)
        result, sample = profile_with_sample(spec)
    except (InsightsmithError, OSError) as exc:
        _fail(exc)
    except PolarsError as exc:
        hint = f" (read as {spec.format.value})" if spec is not None else ""
        _fail(f"could not parse {path}{hint}: {_first_line(exc)}")

    # With --json, stdout carries the JSON and nothing else: every status line,
    # panel and prompt goes to stderr so the output still parses.
    status = errors if as_json else console
    card = build_card(result, sample)
    try:
        config = _configured(status)
        chosen = engine or config.engine
        isolation = _check_isolation(config)
        _warm_up(Router(), "coder", force=force)
        answer = CoderAgent(
            router=Router(), guide=guide, engine=chosen, recipes=recipes, isolation=isolation
        ).answer(
            card,
            sample,
            question,
            approve=approve,
            on_code=partial(_confirm, out=status) if approve else None,
            critic=CriticAgent(router=Router()) if critique else None,
            profile=result,
        )
    except InsightsmithError as exc:
        _fail(exc)

    saved: list[str] = []
    if chart and answer.frame is not None:
        saved = _draw(answer, card, out, dark=dark, status=status)
    elif chart:
        errors.print("[yellow]nothing to chart: the answer is a single value[/]")

    # §8 puts the narrator after the chart, and before either output surface, so
    # `--json` carries the same sentence the terminal prints.
    story = ""
    if narrate:
        story = NarratorAgent(router=Router()).narrate(
            question,
            frame=answer.frame,
            value=answer.value,
            critique=answer.critique,
            refused=answer.refused,
        )

    if as_json:
        console.print_json(
            json.dumps(
                {
                    "schema_version": JSON_SCHEMA_VERSION,
                    "question": answer.question,
                    "artifacts": saved,
                    "code": answer.code,
                    "explanation": answer.explanation,
                    "kind": answer.kind,
                    "value": answer.value,
                    "rows": None if answer.frame is None else answer.frame.to_dicts(),
                    "attempts": len(answer.attempts),
                    "narrative": story,
                    "critique": _critique_payload(answer.critique),
                },
                default=str,
            )
        )
        return
    _render_answer(answer, show_code=show_code, narrative=story)


def _draw(
    answer: Answer,
    card: Any,
    out: Path,
    *,
    dark: bool,
    both: bool = False,
    status: Console = console,
) -> list[str]:
    """:func:`~insightsmith.viz.draw.draw`, saying problems on stderr."""
    return draw(answer, card, out, dark=dark, both=both, status=status, warn=errors)


def _confirm(code: str, *, out: Console = console) -> bool:
    """The human-in-the-loop layer from §7, shown before anything runs."""
    out.print(Panel(escape(code), title="about to run", expand=False))
    return typer.confirm("Run this?", default=False, err=out is errors)


def _render_answer(answer: Answer, *, show_code: bool, narrative: str = "") -> None:
    if show_code:
        console.print(Panel(escape(answer.code), title="code", expand=False))
    if answer.explanation:
        console.print(answer.explanation)

    # Read after the number, "do not rely on this" comes too late.
    unsound = answer.critique is not None and answer.critique.verdict is Verdict.UNSOUND
    if unsound:
        _render_critique(answer.critique)
        console.print()

    if answer.frame is not None:
        table = Table(header_style="bold")
        for column in answer.frame.columns:
            table.add_column(column)
        for row in answer.frame.head(50).iter_rows():
            table.add_row(*[readable(cell) for cell in row])
        console.print(table)
        if answer.frame.height > 50:
            console.print(f"[dim]showing 50 of {answer.frame.height} rows[/]")
    else:
        console.print(f"[bold]{readable(answer.value)}[/]")

    if narrative:
        console.print()
        console.print(narrative)

    retries = len(answer.attempts) - 1
    if retries > 0:
        console.print(f"[dim]took {retries} retry(s) after a failure[/]")
    if not unsound:
        _render_critique(answer.critique)


#: How each verdict reads at a glance, and the colour it wears.
_VERDICT_STYLE: Final[dict[str, tuple[str, str]]] = {
    "sound": ("green", "nothing to flag"),
    "qualified": ("yellow", "read the caveats"),
    "unsound": ("red", "do not rely on this"),
}
_SEVERITY_STYLE: Final[dict[str, str]] = {
    "note": "dim",
    "warning": "yellow",
    "serious": "red",
}


def _render_critique(critique: Critique | None) -> None:
    """Caveats are the deliverable here; an unread caveat is no caveat at all."""
    if critique is None:
        return
    colour, gloss = _VERDICT_STYLE.get(critique.verdict.value, ("dim", ""))
    console.print(
        f"\n[{colour}]{critique.verdict.value}[/] "
        f"[dim](confidence {critique.confidence:.2f}) · {gloss}[/]"
    )
    for caveat in critique.caveats:
        style = _SEVERITY_STYLE.get(caveat.severity.value, "dim")
        console.print(f"  [{style}]•[/] {escape(caveat.message)}")


def _critique_payload(critique: Critique | None) -> dict[str, Any] | None:
    if critique is None:
        return None
    return {
        "verdict": critique.verdict.value,
        "confidence": critique.confidence,
        "answered": critique.answered,
        "caveats": [
            {"code": c.code, "severity": c.severity.value, "message": c.message}
            for c in critique.caveats
        ],
    }


#: Where to send someone whose platform we cannot give a one-liner for.
OLLAMA_DOCS: Final = "https://ollama.com/download"
#: Minutes, because a model is gigabytes and a slow connection is not a hang.
_PULL_TIMEOUT: Final = 3600.0

_INSTALL_HINTS: Final[dict[str, str]] = {
    "Linux": "curl -fsSL https://ollama.com/install.sh | sh",
    "Darwin": "brew install ollama     # or download the app from " + OLLAMA_DOCS,
    "Windows": f"winget install Ollama.Ollama     # or download from {OLLAMA_DOCS}",
}


@app.command()
def forge(
    path: Annotated[Path, typer.Argument(help="Data file to analyse.")],
    questions: Annotated[
        list[str] | None,
        typer.Argument(help="Questions to answer. Omitted, the ideas are proposed and answered."),
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Directory for the report and its figures.")
    ] = Path("insightsmith-out"),
    limit: Annotated[
        int, typer.Option("--limit", "-n", help="How many proposed ideas to answer.")
    ] = 5,
    engine: Annotated[
        Engine | None,
        typer.Option("--engine", help="Dataframe API the generated code is written against."),
    ] = None,
    chart: Annotated[
        bool, typer.Option("--chart/--no-chart", help="Draw each answer that has a table.")
    ] = True,
    critique: Annotated[
        bool, typer.Option("--critique/--no-critique", help="Check each answer for caveats.")
    ] = True,
    narrate: Annotated[
        bool, typer.Option("--narrate/--no-narrate", help="Say what each result means, in words.")
    ] = True,
    notebook: Annotated[
        bool, typer.Option("--notebook/--no-notebook", help="Also write a runnable notebook.")
    ] = True,
    pdf: Annotated[
        bool, typer.Option("--pdf", help="Also print the report to PDF. Needs insightsmith[pdf].")
    ] = False,
    dark: Annotated[bool, typer.Option("--dark", help="Render figures on a dark surface.")] = False,
    approve: Annotated[
        bool,
        typer.Option("--approve", help="Show each snippet and ask before running it."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Load the model even when it does not fit in free memory."),
    ] = False,
) -> None:
    """Run a full pass over the data and forge it into a report.

    One question at a time is `ask`. This is the whole job: propose the analyses,
    answer each one, critique it, chart it, and hammer the lot into a deliverable.
    """
    spec = None
    try:
        spec = sniff(path)
        profile_result, sample = profile_with_sample(spec)
    except (InsightsmithError, OSError) as exc:
        _fail(exc)
    except PolarsError as exc:
        hint = f" (read as {spec.format.value})" if spec is not None else ""
        _fail(f"could not parse {path}{hint}: {_first_line(exc)}")

    card = build_card(profile_result, sample)

    asked = list(questions or [])
    try:
        config = _configured()
        router = Router(config=config)
        chosen = engine or config.engine
        isolation = _check_isolation(config)
        _warm_up(router, "coder" if asked else "planner", force=force)
    except InsightsmithError as exc:
        _fail(exc)
    # Two lists, because they mean different things: a failure was attempted,
    # and an idea beyond -n never was.
    failed: list[str] = []
    not_run: list[str] = []
    if not asked:
        console.print(f"[dim]proposing analyses for {escape(path.name)}...[/]")
        try:
            proposed = IdeationAgent(router=router).propose(card, limit=max(limit, MAX_IDEAS))
        except InsightsmithError as exc:
            _fail(exc)
        asked = [idea.question for idea in proposed[:limit]]
        not_run = [idea.question for idea in proposed[limit:]]
        if not asked:
            _fail("no analyses proposed; pass questions explicitly")

    out.mkdir(parents=True, exist_ok=True)
    findings: list[Finding] = []
    for index, question in enumerate(asked, 1):
        console.print(f"[dim]{index}/{len(asked)}[/] {escape(question)}")
        try:
            answer = CoderAgent(router=router, engine=chosen, isolation=isolation).answer(
                card,
                sample,
                question,
                approve=approve,
                on_code=partial(_confirm, out=console) if approve else None,
                critic=CriticAgent(router=router) if critique else None,
                profile=profile_result,
            )
        except InsightsmithError as exc:
            # One question failing is not the run failing. Say so and carry on,
            # or a four-question report is lost to the fifth.
            errors.print(f"[yellow]skipped:[/] {escape(_first_line(exc))}")
            failed.append(question)
            continue

        story = ""
        if narrate:
            story = NarratorAgent(router=router).narrate(
                question,
                frame=answer.frame,
                value=answer.value,
                critique=answer.critique,
                refused=answer.refused,
            )
        png = chart_html = png_flipped = None
        if chart and answer.frame is not None:
            drawn = _draw(answer, card, out, dark=dark, both=True)
            if len(drawn) >= 2:
                png, chart_html = Path(drawn[0]), Path(drawn[1])
            if len(drawn) == 3:
                png_flipped = Path(drawn[2])
        findings.append(
            Finding(
                question=question,
                code=answer.code,
                narrative=story,
                kind=answer.kind,
                value=answer.value,
                frame=answer.frame,
                critique=answer.critique,
                attempts=max(1, len(answer.attempts)),
                png=png,
                png_flipped=png_flipped,
                chart_html=chart_html,
                dark=dark,
            )
        )

    if not findings:
        _fail("nothing to report: every question failed")

    report = Report(
        source=path,
        profile=profile_result,
        findings=_ranked_findings(findings),
        unanswered=not_run,
        failed=failed,
        limit=limit if not_run else None,
        card_hash=getattr(card, "hash", ""),
        engine=chosen.value,
        models=router.resolved,
        dark=dark,
    )
    written = _write_report(report, out, notebook=notebook, pdf=pdf)
    console.print()
    console.print(
        f"[green]forged[/] {len(findings)} finding(s) from {escape(path.name)}"
        + (f", {len(failed)} could not be answered" if failed else "")
        + (f", {len(not_run)} not attempted (beyond -n {limit})" if not_run else "")
    )
    for line in written:
        console.print(f"  {line}")


def _check_isolation(config: Config) -> Isolation:
    """Refuse now if isolation is required and missing; say once if auto does without.

    Now rather than at the first snippet: by then the model has loaded and
    written code, minutes on a small machine, all for a refusal. macOS and
    Windows say nothing under ``auto``, because nothing there could be installed
    to change it, and SECURITY.md says so.
    """
    mode = config.sandbox.isolation
    if mode is Isolation.OFF:
        return mode
    reason = unavailable_reason()
    if reason is None:
        return mode
    if mode is Isolation.REQUIRED:
        raise IsolationError(required_message(reason))
    if sys.platform.startswith("linux"):
        errors.print(
            f"[yellow]generated code will run without OS isolation: {escape(reason)}.[/] "
            '[dim]Install bubblewrap, or set isolation = "off" under \\[sandbox] to hide this.[/]'
        )
    return mode


def _warm_up(router: Router, role: str, *, force: bool = False) -> None:
    """Load the first model before the first question, saying so on stderr.

    A cold model otherwise loads inside the first request's timeout, and on a
    busy machine the load alone used it up. A model Ollama already holds is left
    alone, so a second question in a row costs one ``/api/ps``.

    A model that needs more than the memory free right now is refused unless
    ``force`` is set: Ollama would load it anyway, swap, and can freeze the machine.
    """
    reference = router.config.model_for(role)
    if reference is None:
        return
    name, model = split_model(reference)
    if name != "ollama":
        return
    provider = router.provider_for(name)
    if not isinstance(provider, OllamaProvider):
        return
    try:
        loaded = {_tagged(resident) for resident in provider.resident()}
    except InsightsmithError:
        loaded = set()  # the warm-up below says what is wrong, if anything is
    if _tagged(model) in loaded:
        return
    estimate = _configured_fit(provider, model, _machine())
    if estimate is not None and estimate[0].total_gb > estimate[1]:
        warning = _too_big(model, *estimate)
        if not force:
            raise ProviderError(f"{warning} Use a smaller model, or pass --force.")
        errors.print(f"[yellow]{escape(warning)} Loading it anyway (--force).[/]")
    errors.print(f"[dim]loading {escape(model)} …[/]")
    provider.warm_up(model)


def _tagged(model: str) -> str:
    """Ollama lists ``qwen3`` as ``qwen3:latest``."""
    return model if ":" in model else f"{model}:latest"


#: The system and its accelerators, as a call that probes them.
Machine = Callable[[], tuple[SystemInfo, list[Accelerator]]]


def _machine() -> Machine:
    """Probe on first use only, so a model of unknown size costs no probe."""

    @cache
    def probe() -> tuple[SystemInfo, list[Accelerator]]:
        system = probe_system()
        return system, detect_accelerators(system)

    return probe


def _configured_fit(
    provider: OllamaProvider, model: str, machine: Machine
) -> tuple[Fit, float] | None:
    """What a configured model needs at the session's ``num_ctx``, and the memory free now.

    The shape comes from ``/api/show``, or the file size from ``/api/tags`` when
    the shape is incomplete. ``None`` when Ollama can tell neither: a guess here
    would read as a measurement.
    """
    catalog = load_catalog()
    try:
        spec = spec_from_ollama(model, provider.show(model))
        file_gb = None
        if spec.params_b <= 0 or spec.default_quant not in catalog.bytes_per_param:
            file_gb = provider.size_gb(model)
            if file_gb is None:
                return None
    except InsightsmithError:
        return None
    system, accelerators = machine()
    fit = fit_configured(
        spec, catalog, system, accelerators, context=provider.num_ctx, file_gb=file_gb
    )
    return None if fit is None else (fit, free_memory_gb(system, accelerators))


def _too_big(model: str, fit: Fit, free: float) -> str:
    return (
        f"{model} needs about {fit.total_gb:.0f} GB; this machine has {free:.0f} GB free. "
        "It will swap and may freeze the machine."
    )


def _memory_entry(provider: OllamaProvider, model: str, machine: Machine) -> dict[str, Any]:
    """The memory columns ``models`` and ``doctor`` show for one configured model."""
    estimate = _configured_fit(provider, model, machine)
    if estimate is None:
        return {}
    fit, free = estimate
    try:
        loaded = _tagged(model) in {_tagged(name) for name in provider.resident()}
    except InsightsmithError:
        loaded = False
    return {
        "memory_gb": round(fit.total_gb, 1),
        "placement": fit.placement.value,
        "free_gb": round(free, 1),
        # Already loaded, its memory is part of what is in use.
        "fits_free_memory": loaded or fit.total_gb <= free,
    }


def _memory_cell(row: dict[str, Any]) -> str:
    if "memory_gb" not in row:
        return "-"
    cell = f"{row['memory_gb']:.1f} GB"
    if not row["fits_free_memory"]:
        cell += f" [yellow](only {row['free_gb']:.0f} GB free)[/]"
    return cell


#: Caveats that say a finding rests on groups too small to compare.
_SMALL_GROUPS: Final = frozenset({"tiny-groups", "singleton-groups"})


def _ranked_findings(findings: list[Finding]) -> list[Finding]:
    """Findings that rest on groups too small to compare go after the rest.

    A report's first findings are the ones a reader takes away, and qwen3:8b led
    its third with groups of n = 1. The sort is stable, so everything else keeps
    the order it was asked in.
    """

    def small(finding: Finding) -> bool:
        caveats = finding.critique.caveats if finding.critique is not None else []
        return any(caveat.code in _SMALL_GROUPS for caveat in caveats)

    return sorted(findings, key=small)


# `report` is what a reader will guess; `forge` is the name. Hidden so the help
# stays one command per job, and aliased rather than duplicated so they cannot drift.
app.command("report", hidden=True)(forge)


def _write_report(report: Report, out: Path, *, notebook: bool, pdf: bool) -> list[str]:
    """Every surface the run asked for, and where each landed."""
    written: list[str] = []
    page = render_html(report)
    for name, payload in (("report.md", render_markdown(report)), ("report.html", page)):
        target = out / name
        target.write_text(payload, encoding="utf-8")
        written.append(str(target))
    if notebook:
        target = out / "report.ipynb"
        target.write_text(render_notebook(report), encoding="utf-8")
        written.append(str(target))
    if pdf:
        from insightsmith.report import render_pdf

        try:
            target = out / "report.pdf"
            target.write_bytes(render_pdf(page, base_url=out))
            written.append(str(target))
        except InsightsmithError as exc:
            # The HTML is already on disk, so this is a missing surface, not a
            # failed run: print it to a browser and use its print dialogue.
            errors.print(f"[yellow]no pdf written:[/] {escape(str(exc))}")
    return written


@app.command()
def chat(
    path: Annotated[Path, typer.Argument(help="Data file to talk about.")],
    engine: Annotated[
        Engine | None,
        typer.Option("--engine", help="Dataframe API the generated code is written against."),
    ] = None,
    critique: Annotated[
        bool,
        typer.Option("--critique/--no-critique", help="Check each answer for caveats."),
    ] = True,
    show_code: Annotated[
        bool, typer.Option("--code/--no-code", help="Print the code behind each answer.")
    ] = True,
    approve: Annotated[
        bool,
        typer.Option("--approve", help="Show each snippet and ask before running it."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Load the model even when it does not fit in free memory."),
    ] = False,
) -> None:
    """Ask questions about one file, in a conversation that remembers.

    `ask` pays for sniffing, loading and profiling on every question and forgets
    the answer. This keeps all three, so a follow-up can refer to what came
    before. Every toggle is also a slash command, so nothing here is a decision
    you are stuck with.
    """
    spec = None
    try:
        spec = sniff(path)
        profile_result, sample = profile_with_sample(spec)
    except (InsightsmithError, OSError) as exc:
        _fail(exc)
    except PolarsError as exc:
        hint = f" (read as {spec.format.value})" if spec is not None else ""
        _fail(f"could not parse {path}{hint}: {_first_line(exc)}")

    try:
        config = _configured()
        isolation = _check_isolation(config)
    except InsightsmithError as exc:
        _fail(exc)
    state = SessionState(
        source=path,
        card=build_card(profile_result, sample),
        profile=profile_result,
        frame=sample,
        engine=engine or config.engine,
        critique=critique,
        show_code=show_code,
        isolation=isolation,
    )
    try:
        _warm_up(Router(), "coder", force=force)
    except InsightsmithError as exc:
        _fail(exc)
    repl.run(state, console=console, confirm=partial(_confirm, out=console) if approve else None)


@app.command()
def init(
    pull: Annotated[
        bool, typer.Option("--pull/--no-pull", help="Offer to download the models that fit.")
    ] = True,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Pull without asking. Models are gigabytes.")
    ] = False,
    context: Annotated[
        int, typer.Option("--context", "-c", help="Context length to size the KV cache for.")
    ] = DEFAULT_CONTEXT,
) -> None:
    """Set up configuration and check that a local model is actually available."""
    try:
        path, created = ensure_config()
    except InsightsmithError as exc:
        _fail(exc)
    console.print(f"[green]config[/] {'created' if created else 'already present'} at {path}")

    binary = shutil.which("ollama")
    if binary is None:
        _explain_missing_ollama()
        return
    console.print(f"[green]ollama[/] found at {binary}")

    installed = detect_installed_models()
    if installed:
        console.print(f"[dim]installed models: {', '.join(sorted(installed))}[/]")
    else:
        console.print("[yellow]no models pulled yet[/]")

    system = probe_system()
    accelerators = detect_accelerators(system)
    picks = recommend(system, accelerators, load_catalog(), context=context, installed=installed)
    # EXCLUDED is the recommender's way of saying it will not run here at all.
    fitting = [r for r in picks if r.fit.placement is not Placement.EXCLUDED]
    if not fitting:
        errors.print(
            "[yellow]no catalogued model fits this machine at "
            f"{context:,} context. Try `ismith doctor -c 4096` to see the margins.[/]"
        )
        return

    table = Table(header_style="bold", title="what fits this machine")
    for column in ("role", "model", "weights", "kv cache", "runs on", "installed"):
        table.add_column(column)
    for pick in fitting:
        table.add_row(
            pick.role,
            pick.model.tag,
            f"{pick.fit.weights_gb:.1f} GB",
            f"{pick.fit.kv_cache_gb:.1f} GB",
            pick.fit.placement.value,
            "yes" if pick.installed else "no",
        )
    console.print(table)

    missing = sorted({p.model.tag for p in fitting if not p.installed})
    if not missing:
        console.print("[green]every recommended model is already pulled.[/]")
        _report_reachable()
        return

    if not pull:
        console.print("\nTo fetch them:")
        for tag in missing:
            console.print(f"  ollama pull {tag}")
        return

    console.print(f"\n[bold]{len(missing)}[/] model(s) to download: {', '.join(missing)}")
    if not yes and not typer.confirm("Pull them now? Each is several GB", default=False):
        console.print("Skipped. Run `ismith init --pull --yes` when ready.")
        return

    for tag in missing:
        console.print(f"[dim]ollama pull {tag}[/]")
        if not stream_command(["ollama", "pull", tag], timeout=_PULL_TIMEOUT):
            errors.print(f"[yellow]could not pull {tag}; try `ollama pull {tag}` directly[/]")
    _report_reachable()


def _configured(status: Console = console) -> Config:
    """Load configuration, writing a default file the first time there is none.

    The alternative was telling every new user where the file goes and leaving
    them to write it. A commented default is a better first contact, and because
    its values *are* the defaults, creating it changes nothing about the run.
    A home directory that cannot be written is not an error worth stopping for.
    """
    try:
        path, created = ensure_config()
    except InsightsmithError:
        return load_config()
    if created:
        status.print(f"[dim]created {path}[/]")
    return load_config()


def _explain_missing_ollama() -> None:
    """Say how to install it here, rather than pointing at a generic page."""
    errors.print("[yellow]ollama not found on PATH.[/]")
    hint = _INSTALL_HINTS.get(platform.system())
    console.print("\ninsightsmith runs models locally, so it needs Ollama (or another")
    console.print("OpenAI-compatible endpoint set in the config file).\n")
    if hint:
        console.print(f"  {hint}")
    else:
        console.print(f"  Install it from {OLLAMA_DOCS}")
    console.print(f"\nThen run [bold]ismith init[/] again. Docs: {OLLAMA_DOCS}")


def _report_reachable() -> None:
    """Confirm the server answers, which having the binary does not guarantee."""
    if run_command(["ollama", "list"], timeout=10.0) is None:
        errors.print(
            "[yellow]ollama is installed but not answering. Start it with `ollama serve`.[/]"
        )
        return
    console.print("\n[green]ready.[/] Try: [bold]ismith look <file>[/]")


@app.command()
def doctor(
    context: Annotated[
        int, typer.Option("--context", "-c", help="Context length to size the KV cache for.")
    ] = DEFAULT_CONTEXT,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the report as JSON instead of tables.")
    ] = False,
) -> None:
    """Probe this machine and recommend models that actually fit."""
    system = probe_system()
    accelerators = detect_accelerators(system)
    catalog = load_catalog()
    installed = detect_installed_models()
    picks = recommend(system, accelerators, catalog, context=context, installed=installed)
    configured = _configured_rows(installed, lambda: (system, accelerators))

    if as_json:
        payload = {
            "schema_version": JSON_SCHEMA_VERSION,
            "system": _as_dict(system),
            "accelerators": _as_dict(accelerators),
            "context": context,
            "installed": installed,
            "recommendations": _as_dict(picks),
            "configured": configured,
        }
        console.print_json(json.dumps(payload, default=str))
        return

    console.print(Panel(_machine_lines(system, accelerators), title="machine", expand=False))
    if configured:
        console.print(_configured_table(configured))
    if not picks:
        console.print("[yellow]nothing in the catalog fits this machine[/]")
        return
    console.print(_recommend_table(picks, context))
    console.print(
        "[dim]Throughput is estimated from published peak memory bandwidth, "
        "not measured on this machine.[/]"
    )


@app.command()
def models(
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the report as JSON instead of a table.")
    ] = False,
) -> None:
    """Show which model each role resolves to, and how it will be asked."""
    try:
        config = _configured()
    except InsightsmithError as exc:
        _fail(exc)

    rows: list[dict[str, Any]] = []
    router = Router(config=config)
    machine = _machine()
    for role in sorted(config.roles):
        entry: dict[str, Any] = {"role": role, "model": config.roles[role]}
        try:
            route = router.route(role)
        except InsightsmithError as exc:
            entry |= {"reachable": False, "detail": str(exc)}
        else:
            entry |= {
                "reachable": True,
                "local": route.local,
                "strategy": route.strategy.value,
                "context_window": route.capabilities.context_window,
                "tool_calling": route.capabilities.tool_calling,
            }
            if isinstance(route.provider, OllamaProvider):
                entry |= _memory_entry(route.provider, route.model, machine)
        rows.append(entry)

    if as_json:
        console.print_json(
            json.dumps(
                {
                    "schema_version": JSON_SCHEMA_VERSION,
                    "config_path": str(config.path) if config.path else None,
                    "local_only": config.budget.local_only,
                    "roles": rows,
                },
                default=str,
            )
        )
        return

    if config.path is not None:
        console.print(f"config: {config.path}")
    else:
        # Only reachable when the file could not be written, since loading now
        # creates one. Naming the path is still the useful thing to say.
        console.print(
            f"config: none found and [bold]{DEFAULT_CONFIG_PATH}[/] could not be "
            "created — using defaults."
        )
    if config.budget.local_only:
        console.print("[green]local_only is on — remote providers are refused[/]")
    console.print(_models_table(rows))


def _configured_rows(installed: list[str], machine: Machine) -> list[dict[str, Any]]:
    """What each configured Ollama model needs, for the models this machine has.

    A model Ollama does not hold is skipped: there is nothing to load, and
    asking about it would only reach a server that may not be running.
    """
    have = {_tagged(name) for name in installed}
    try:
        config = load_config()
    except InsightsmithError:
        return []
    router = Router(config=config)
    rows: list[dict[str, Any]] = []
    for role in sorted(config.roles):
        name, model = split_model(config.roles[role])
        if name != "ollama" or _tagged(model) not in have:
            continue
        try:
            provider = router.provider_for(name)
        except InsightsmithError:
            continue
        if isinstance(provider, OllamaProvider):
            entry = _memory_entry(provider, model, machine)
            if entry:
                rows.append({"role": role, "model": model, "num_ctx": provider.num_ctx} | entry)
    return rows


def _configured_table(rows: list[dict[str, Any]]) -> Table:
    table = Table(title="configured models", header_style="bold")
    for name, justify in (
        ("role", "left"),
        ("model", "left"),
        ("context", "right"),
        ("memory", "right"),
        ("placement", "left"),
    ):
        table.add_column(name, justify=justify)  # type: ignore[arg-type]
    for row in rows:
        table.add_row(
            row["role"],
            row["model"],
            f"{row['num_ctx']:,}",
            _memory_cell(row),
            row["placement"],
        )
    return table


def _models_table(rows: list[dict[str, Any]]) -> Table:
    table = Table(title="roles", header_style="bold")
    for name in ("role", "model", "where", "context", "structured output", "memory"):
        table.add_column(name)
    for row in rows:
        if not row["reachable"]:
            table.add_row(
                row["role"],
                row["model"],
                "[red]unreachable[/]",
                "-",
                f"[dim]{row['detail'][:60]}[/]",
                "-",
            )
            continue
        table.add_row(
            row["role"],
            row["model"],
            "[green]local[/]" if row["local"] else "[yellow]remote[/]",
            f"{row['context_window']:,}",
            row["strategy"].replace("_", " "),
            _memory_cell(row),
        )
    return table


def _machine_lines(system: SystemInfo, accelerators: list[Accelerator]) -> str:
    cpu = system.cpu
    cores = (
        f"{cpu.physical_cores} cores / {cpu.logical_cores} threads"
        if cpu.physical_cores and cpu.logical_cores
        else "unknown core count"
    )
    lines = [
        f"[bold]os[/]      {system.os_name} {system.os_release} ({system.arch})",
        f"[bold]cpu[/]     {cpu.model} — {cores}",
        f"[bold]memory[/]  {system.memory.total_gb:.1f} GB total, "
        f"{system.memory.available_gb:.1f} GB available",
        f"[bold]disk[/]    {system.disk_free_gb:.1f} GB free",
    ]
    if not accelerators:
        lines.append("[yellow]gpu[/]     none detected — models will run on the CPU")
    for device in accelerators:
        memory = f"{device.memory_total_gb:.1f} GB" if device.memory_total_gb else "unknown memory"
        suffix = " (unified)" if device.unified else ""
        low = "" if device.confidence >= 1.0 else "  [yellow](low confidence)[/]"
        lines.append(f"[bold]gpu[/]     {device.name} — {memory}{suffix}{low}")
    return "\n".join(lines)


def _recommend_table(picks: list[Recommendation], context: int) -> Table:
    table = Table(title=f"recommended models at {context:,} context", header_style="bold")
    for name, justify in (
        ("role", "left"),
        ("model", "left"),
        ("weights", "right"),
        ("kv cache", "right"),
        ("total", "right"),
        ("placement", "left"),
        ("tok/s", "right"),
    ):
        table.add_column(name, justify=justify)  # type: ignore[arg-type]

    for pick in picks:
        fit = pick.fit
        placement = fit.placement.value
        if fit.n_gpu_layers is not None:
            placement += f" ({fit.n_gpu_layers} layers)"
        speed = "unknown" if fit.tokens_per_second is None else f"~{fit.tokens_per_second:.0f}"
        table.add_row(
            pick.role,
            pick.model.tag + ("  [green]*[/]" if pick.installed else ""),
            f"{fit.weights_gb:.2f} GB",
            f"{fit.kv_cache_gb:.2f} GB",
            f"{fit.total_gb:.2f} GB",
            placement,
            speed,
        )
    return table


def _fail(message: object) -> NoReturn:
    """Report and exit 1.

    ``escape`` matters: without it rich reads the ``[excel]`` in "pip install
    insightsmith[excel]" as a style tag and silently drops it, leaving the user
    with an install command that omits the extra they need.
    """
    errors.print(f"[bold red]error[/]: {escape(str(message))}")
    raise typer.Exit(1)


def _first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0]


def _render(result: Profile) -> None:
    console.print(Panel(_source_lines(result.source), title="source", expand=False))
    console.print(result.summary())
    console.print(_columns_table(result))
    if result.candidate_keys:
        console.print(f"candidate keys: {', '.join(result.candidate_keys)}")
    if result.issues:
        console.print(_issues_table(result))


def _source_lines(spec: SourceSpec) -> str:
    lines = [
        f"[bold]format[/]    {spec.format.value}",
        f"[bold]encoding[/]  {spec.encoding}",
    ]
    if spec.compression is not Compression.NONE:
        lines.append(f"[bold]compressed[/] {spec.compression.value}")
    if spec.dialect is not None:
        d = spec.dialect
        lines.append(
            f"[bold]dialect[/]   delimiter={d.delimiter!r} decimal={d.decimal!r} "
            f"header={d.has_header}"
        )
    style = "green" if spec.confidence >= CONFIDENCE_THRESHOLD else "yellow"
    lines.append(f"[bold]confidence[/] [{style}]{spec.confidence:.0%}[/]")
    # Below the threshold the assumptions are the point, so never hide them.
    lines.extend(f"[yellow]assumed[/]   {w}" for w in spec.warnings)
    return "\n".join(lines)


def _columns_table(result: Profile) -> Table:
    table = Table(title="columns", header_style="bold")
    for column, justify in (
        ("column", "left"),
        ("dtype", "left"),
        ("semantic", "left"),
        ("nulls", "right"),
        ("unique", "right"),
        ("detail", "left"),
    ):
        table.add_column(column, justify=justify)  # type: ignore[arg-type]

    for col in result.columns:
        nulls = f"{col.null_rate:.0%}" if col.null_count else "-"
        table.add_row(
            col.name,
            col.schema.dtype,
            col.schema.semantic.value,
            nulls,
            f"{col.n_unique:,}",
            _detail(col),
        )
    return table


def _detail(col: ColumnProfile) -> str:
    if col.numeric is not None:
        n = col.numeric
        detail = f"min {n.minimum:g} · med {n.median:g} · max {n.maximum:g}"
        if col.iqr_outliers or col.modified_z_outliers:
            detail += f" · outliers {col.iqr_outliers} iqr / {col.modified_z_outliers} mad"
        return detail
    if col.temporal is not None:
        return f"{col.temporal.earliest} → {col.temporal.latest}"
    if col.categorical is not None and col.categorical.top:
        return " · ".join(f"{value} ({count})" for value, count in col.categorical.top[:3])
    if col.text is not None:
        t = col.text
        return f"length {t.min_length}-{t.max_length} (mean {t.mean_length:.1f})"
    return ""


def _issues_table(result: Profile) -> Table:
    table = Table(title="quality notes", header_style="bold")
    table.add_column("severity")
    table.add_column("column")
    table.add_column("note")
    for issue in result.issues:
        colour = "yellow" if issue.severity is Severity.WARNING else "dim"
        table.add_row(f"[{colour}]{issue.severity.value}[/]", issue.column or "-", issue.message)
    return table


def _as_dict(value: Any) -> Any:
    """Dataclasses to plain JSON, with enums and paths flattened to strings."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _as_dict(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_as_dict(v) for v in value]
    if isinstance(value, dict):
        return {k: _as_dict(v) for k, v in value.items()}
    return value
