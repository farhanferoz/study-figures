"""Writes a figure with what stands behind it: the picture, a table of every plotted value and a note of how each is computed."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from study_figures.checks import FigureError, check, words_on
from study_figures.look import Look
from study_figures.plotted import Plotted, Sketch, as_table, said_faults


def save(
    fig: Figure,
    path: Path,
    message: str,
    table: pd.DataFrame,
    note: str,
    look: Look,
    plotted: Sequence[Plotted] | Sketch | None = None,
    *,
    steps_differ: str = "",
    caption: str = "",
) -> None:
    """Checks the figure, then writes ``path`` (a picture), beside it the CSV of ``table`` and the note, and closes it.

    ``message``: the one sentence a reader should take from the figure; it opens the note.
    ``plotted``: what each axis and column shows; a figure that does not say it is refused (``plotted.said_faults``, which also explains ``steps_differ``).
    ``caption``: only for a figure that never goes without it, such as a paper's: its words count as the figure's.

    Raises:
        FigureError: a reader could not read the figure (``checks.check``) or not know what it plots, or ``path`` names no picture; nothing is written.
    """
    if path.suffix.lstrip(".") not in fig.canvas.get_supported_filetypes():
        raise FigureError(f"{path.name} is no picture: end its name in .png, .svg or .pdf.")
    try:
        if faults := said_faults(f"{words_on(fig)} {caption}", plotted, look, steps_differ):
            raise FigureError(f"{path.name} does not say what it plots:\n" + "\n".join(faults))
        check(fig, look)
        path.parent.mkdir(parents=True, exist_ok=True)
        with look.fonts():
            fig.savefig(path, dpi=look.dpi)
    finally:
        plt.close(fig)
    table.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(f"# {path.name}\n\n{message}\n\n{note}\n\n{as_table(plotted)}\n\nEvery plotted value is in `{path.with_suffix('.csv').name}`.\n")
