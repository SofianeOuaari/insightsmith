"""Draw an answer and save it, for every surface that offers a chart.

``ask --chart``, ``forge`` and ``/chart`` in ``chat`` do the same three things:
ask for a spec, render it, and record where the figure came from. One function
keeps them from drifting, and living outside the CLI is what lets the REPL use
it: the CLI imports the REPL, so the REPL cannot import the CLI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape

from insightsmith.agents.coder import Answer
from insightsmith.agents.viz import VizAgent
from insightsmith.errors import InsightsmithError
from insightsmith.execution.artifacts import MAX_SLUG, ArtifactStore, slugify
from insightsmith.llm.router import Router

__all__ = ["draw"]


def draw(
    answer: Answer,
    card: Any,
    out: Path,
    *,
    dark: bool,
    status: Console,
    warn: Console,
    both: bool = False,
    router: Router | None = None,
) -> list[str]:
    """Choose a chart, render both forms, and record where they came from.

    ``both`` also renders the opposite colour mode. A report is written once and
    read later, on a machine whose dark-mode setting nobody knew at the time, so
    a figure baked in one mode lands on a page in the other. Re-rendering costs
    a second matplotlib pass against an LLM call that already dominates the run.

    The saved line goes to ``status`` and a chart that cannot be drawn is said
    on ``warn``; neither stops the caller.
    """
    from insightsmith.viz.render import render_html, render_png

    frame = answer.frame
    if frame is None:  # pragma: no cover - guarded by the caller
        return []
    try:
        spec = VizAgent(router=router or Router()).choose(frame, answer.question, card)
    except (InsightsmithError, ValueError) as exc:
        warn.print(f"[yellow]no chart drawn: {escape(str(exc))}[/]")
        return []

    mode = "dark" if dark else "light"
    store = ArtifactStore(out)
    meta = {
        "title": spec.title or answer.question,
        "question": answer.question,
        "card_hash": card.hash if card is not None else "",
        "code": answer.code,
    }
    stem = spec.title or answer.question
    try:
        png = store.write_bytes(f"{stem}.png", render_png(spec, frame, mode=mode), **meta)
        html = store.write_text(f"{stem}.html", render_html(spec, frame, mode=mode), **meta)
        paths = [str(png.path), str(html.path)]
        if both:
            other = "light" if dark else "dark"
            # Budget for the suffix before the name is cut, or a long title
            # loses the "-dark" and collides with the light file it names.
            room = slugify(stem, limit=MAX_SLUG - len(other) - 1)
            flipped = store.write_bytes(
                f"{room}-{other}.png", render_png(spec, frame, mode=other), **meta
            )
            paths.append(str(flipped.path))
    except (InsightsmithError, ValueError, OSError) as exc:
        warn.print(f"[yellow]no chart drawn: {escape(str(exc))}[/]")
        return []

    status.print(f"[green]chart[/] {spec.form.value} · saved {png.path} and {html.path.name}")
    return paths
