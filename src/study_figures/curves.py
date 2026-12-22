"""Curves along one input, in panels side by side: each with the exact curve behind it, a band if it has one, and one input marked through all panels.

The caller gives values and names, never a place. The names stand once, in their colours, in a line under the title.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from study_figures.checks import FigureError
from study_figures.look import Look, in_its_fonts
from study_figures.words import LINE_HEIGHT, POINTS

DASHES = (0, (4, 2))  # of an exact curve


@dataclass(frozen=True)
class Curve:
    """Values along the shared input, or at the curve's own places ``along`` (nan: not drawn there).

    ``exact``, the ends of ``band`` and ``deviation``, the half length of its error bars, have the same length. ``dotted``: a dot at every value, where there are few.
    """

    name: str
    values: np.ndarray
    colour: str
    exact: np.ndarray | None = None
    band: tuple[np.ndarray, np.ndarray] | None = None
    deviation: np.ndarray | None = None
    along: np.ndarray | None = None
    dotted: bool = False


@dataclass(frozen=True)
class Panel:
    """The curves of one panel under its title."""

    title: str
    curves: tuple[Curve, ...]


@dataclass(frozen=True)
class Row:
    """Panels that share the axis across: one quantity, on one scale unless ``own_scales`` gives each panel its own."""

    quantity: str
    panels: tuple[Panel, ...]
    own_scales: bool = False


@dataclass(frozen=True)
class Marked:
    """One input followed through every panel."""

    at: float
    words: str


@dataclass(frozen=True)
class Level:
    """One value marked across every panel, the one the curves are read against."""

    at: float
    words: str


def draw_panel(ax: Axes, shared: np.ndarray, panel: Panel, marked: Marked | None, look: Look, bars_at: Sequence[float] = ()) -> None:
    """The lines, bands and dots of one panel, and at the inputs ``bars_at`` the error bars of the curves that have a deviation."""
    for curve in panel.curves:
        x = shared if curve.along is None else curve.along
        if curve.band is not None:
            ax.fill_between(x, *curve.band, color=curve.colour, alpha=look.band_shade, lw=0, zorder=1)
        ax.plot(x, curve.values, "o-" if curve.dotted else "-", color=curve.colour, lw=look.curve_width, ms=look.dot_size, zorder=3)
        if curve.deviation is not None:
            at = [int(np.argmin(np.abs(x - place))) for place in bars_at]
            ax.errorbar(x[at], curve.values[at], yerr=curve.deviation[at], fmt="none", ecolor=curve.colour, elinewidth=look.arrow_width, capsize=look.dot_size / 2, zorder=3)
        if curve.exact is not None:
            ax.plot(x, curve.exact, color=look.ink, lw=look.exact_width, ls=DASHES, zorder=4)
        if marked is not None:
            ax.plot([marked.at], [np.interp(marked.at, x, curve.values)], "o", ms=look.dot_size, color=curve.colour, mec=look.paper, zorder=5)
    if marked is not None:
        ax.axvline(marked.at, color=look.grey, lw=1.0, ls=":", zorder=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=look.text_size, colors=look.ink)


def _names(fig: Figure, rows: Sequence[Row], top: float, look: Look) -> None:
    """The names of all curves in one centred line, each in its colour; ``top`` in inches from the upper edge."""
    colours = {curve.name: curve.colour for row in rows for panel in row.panels for curve in panel.curves}
    texts = [fig.text(0, 1 - top / fig.get_figheight(), name, color=colour, weight="bold", fontsize=look.text_size, va="top") for name, colour in colours.items()]
    widths = [text.get_window_extent().width / fig.dpi for text in texts]
    left = (look.page_width_in - sum(widths) - 2 * look.gap_in * (len(texts) - 1)) / 2
    for text, width in zip(texts, widths, strict=True):
        text.set_x(left / look.page_width_in)
        left += width + 2 * look.gap_in


@in_its_fonts
def draw(x: np.ndarray, rows: Sequence[Row], title: str, look: Look, along: str, marked: Marked | None = None, exact: str = "exact", level: Level | None = None) -> Figure:
    """The panels under a title and the names of the curves: a row for each quantity, on one scale.

    ``along``: what the shared axis is. ``exact``: what the dashed curves are. ``level``: a value of the quantity marked across the panels.

    Raises:
        FigureError: the rows differ in their number of panels.
    """
    if len({len(row.panels) for row in rows}) != 1 or not rows[0].panels:
        raise FigureError(f"every row needs the same number of panels, at least one; here {[len(row.panels) for row in rows]}.")
    columns = len(rows[0].panels)
    line = LINE_HEIGHT / POINTS
    head = look.gap_in * 1.5 + (look.title_size + 2 * look.text_size) * line
    fig, axes = plt.subplots(len(rows), columns, figsize=(look.page_width_in, head + len(rows) * look.panel_in), sharex=True, sharey=False, squeeze=False)
    titles = {panel.title for panel in rows[0].panels}
    for row, places in zip(rows, axes, strict=True):
        for panel, ax in zip(row.panels, places, strict=True):
            draw_panel(ax, x, panel, marked, look)
            if row is rows[0] or panel.title not in titles:  # a column is named once
                ax.set_title(panel.title, fontsize=look.heading_size, weight="bold", color=look.ink)
            if level is not None:
                ax.axhline(level.at, color=look.ink, lw=look.exact_width, ls=":", zorder=2)
        places[0].set_ylabel(row.quantity, fontsize=look.text_size, color=look.ink)
        if not row.own_scales:
            low, high = min(ax.get_ylim()[0] for ax in places), max(ax.get_ylim()[1] for ax in places)
            for ax in places:
                ax.set_ylim(low, high)
                ax.tick_params(labelleft=ax is places[0])
    every = [x, *(c.along for row in rows for panel in row.panels for c in panel.curves if c.along is not None)]
    for ax in axes[-1]:
        ax.set_xlabel(along, fontsize=look.text_size, color=look.ink)
        ax.set_xlim(min(np.nanmin(places) for places in every if len(places)), max(np.nanmax(places) for places in every if len(places)))
    handles = [Line2D([], [], color=look.ink, lw=look.exact_width, ls=DASHES, label=exact)] if any(c.exact is not None for r in rows for p in r.panels for c in p.curves) else []
    if marked is not None:
        handles.append(Line2D([], [], color=look.grey, lw=1.0, ls=":", marker="o", ms=look.dot_size, mfc=look.grey, mec=look.paper, label=marked.words))
    if level is not None:
        handles.append(Line2D([], [], color=look.ink, lw=look.exact_width, ls=":", label=level.words))
    height = fig.get_figheight()
    fig.text(0.5, 1 - look.gap_in / 2 / height, title, fontsize=look.title_size, weight="bold", color=look.ink, ha="center", va="top")
    below = look.gap_in / 2 + look.title_size * line
    _names(fig, rows, below, look)
    below += look.text_size * line
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - below / height), ncol=len(handles), frameon=False, fontsize=look.text_size, borderpad=0)
    fig.tight_layout(rect=(look.edge_in / look.page_width_in, 0, 1 - look.edge_in / look.page_width_in, 1 - head / height))
    return fig
