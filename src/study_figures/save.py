"""Writes a figure with what stands behind it: the picture, a table of every plotted value and a note of how each is computed."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from study_figures.checks import FigureError, check
from study_figures.look import Look


def save(fig: Figure, path: Path, message: str, table: pd.DataFrame, note: str, look: Look) -> None:
    """Checks the figure, then writes ``path`` (a picture), beside it the CSV of ``table`` and the note, and closes it.

    ``message``: the one sentence a reader should take from the figure; it opens the note.

    Raises:
        FigureError: a reader could not read the figure (``checks.check``), or ``path`` names no picture; nothing is written.
    """
    if path.suffix.lstrip(".") not in fig.canvas.get_supported_filetypes():
        raise FigureError(f"{path.name} is no picture: end its name in .png, .svg or .pdf.")
    try:
        check(fig, look)
        path.parent.mkdir(parents=True, exist_ok=True)
        with look.fonts():
            fig.savefig(path, dpi=look.dpi)
    finally:
        plt.close(fig)
    table.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(f"# {path.name}\n\n{message}\n\n{note}\n\nEvery plotted value is in `{path.with_suffix('.csv').name}`.\n")
