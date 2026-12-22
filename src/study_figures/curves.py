"""Curves along one input, in panels side by side: each with the exact curve behind it, a band if it has one, and one input marked through all panels.

The caller gives values and names, never a place. The names stand once, in their colours, in a line under the title.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from study_figures.checks import FigureError
from study_figures.look import Look, in_its_fonts
from study_figures.words import LINE_HEIGHT, POINTS

DASHES = (0, (4, 2))  # of an exact curve


class Mark(StrEnum):
    """How the values of a curve are drawn."""

    LINE = "line"
    DOTTED_LINE = "dotted line"  # with a dot at every value, where there are few
    CLOUD = "cloud"  # a small dot for each value and no line: single rows, in no order


@dataclass(frozen=True)
class Curve:
    """Values along the shared input, or at the curve's own places ``along`` (nan: not drawn there).

    ``exact``, the ends of ``band`` and ``deviation``, the half length of its error bars, have the same length.

    Raises:
        FigureError: one of them has another length than the values.
    """

    name: str
    values: np.ndarray
    colour: str
    exact: np.ndarray | None = None
    band: tuple[np.ndarray, np.ndarray] | None = None
    deviation: np.ndarray | None = None
    along: np.ndarray | None = None
    mark: Mark = Mark.LINE

    def __post_init__(self) -> None:
        """Refuses parts of different lengths."""
        low, high = self.band or (None, None)
        parts = {"exact": self.exact, "the lower end of band": low, "the upper end of band": high, "deviation": self.deviation, "along": self.along}
        if wrong := {name: len(part) for name, part in parts.items() if part is not None and len(part) != len(self.values)}:
            raise FigureError(f"curve {self.name!r} has {len(self.values)} values, but {wrong}: give one number for each value (nan where there is none).")


@dataclass(frozen=True)
class Panel:
    """The curves of one panel under its title."""

    title: str
    curves: tuple[Curve, ...]


@dataclass(frozen=True)
class Row:
    """Panels of one quantity, on one scale along and up unless ``own_scales`` gives each panel its own."""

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
        order = np.argsort(x)
        if curve.band is not None:
            ax.fill_between(x, *curve.band, color=curve.colour, alpha=look.band_shade, lw=0, zorder=1)
        if curve.mark is Mark.CLOUD:
            ax.plot(x, curve.values, "o", color=curve.colour, ms=look.cloud_dot, mew=0, alpha=look.cloud_shade, zorder=2)
        else:
            ax.plot(x, curve.values, "o-" if curve.mark is Mark.DOTTED_LINE else "-", color=curve.colour, lw=look.curve_width, ms=look.dot_size, zorder=3)
        if curve.deviation is not None:
            at = [int(np.argmin(np.abs(x - place))) for place in bars_at]
            ax.errorbar(x[at], curve.values[at], yerr=curve.deviation[at], fmt="none", ecolor=curve.colour, elinewidth=look.arrow_width, capsize=look.dot_size / 2, zorder=3)
        if curve.exact is not None:
            ax.plot(x[order], curve.exact[order], color=look.ink, lw=look.exact_width, ls=DASHES, zorder=4)
        if marked is not None and curve.mark is not Mark.CLOUD:
            if not np.nanmin(x) <= marked.at <= np.nanmax(x):
                raise FigureError(
                    f"curve {curve.name!r} runs from {np.nanmin(x):g} to {np.nanmax(x):g} and has no value at the marked {marked.at:g}: mark a place that every curve reaches."
                )
            ax.plot([marked.at], [np.interp(marked.at, x[order], curve.values[order])], "o", ms=look.dot_size, color=curve.colour, mec=look.paper, zorder=5, clip_on=False)
    if marked is not None:
        ax.axvline(marked.at, color=look.grey, lw=look.marked_width, ls=":", zorder=2)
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


def table(x: np.ndarray, rows: Sequence[Row], along: str) -> pd.DataFrame:
    """Every plotted value, a line for each; ``along`` names the column of the places along the axis. An axis named in two lines is named in one here."""
    parts, along = [], " ".join(along.split())
    for row in rows:
        for panel in row.panels:
            for curve in panel.curves:
                low, high = curve.band or (np.nan, np.nan)
                places = {along: x if curve.along is None else curve.along, "value": curve.values, "low": low, "high": high}
                parts.append(
                    pd.DataFrame(
                        {"quantity": " ".join(row.quantity.split()), "panel": " ".join(panel.title.split()), "curve": curve.name}
                        | places
                        | {"exact": np.nan if curve.exact is None else curve.exact}
                    )
                )
    return pd.concat(parts, ignore_index=True)


def _ends(x: np.ndarray, panels: Sequence[Panel]) -> tuple[float, float]:
    """The first and the last place at which the curves of some panels stand."""
    places = np.concatenate([x if curve.along is None else curve.along for panel in panels for curve in panel.curves])
    return float(np.nanmin(places)), float(np.nanmax(places))


@in_its_fonts
def draw(
    x: np.ndarray, rows: Sequence[Row], title: str, look: Look, along: str, marked: Marked | None = None, exact: str = "exact", level: Level | None = None, band: str = ""
) -> Figure:
    """The panels under a title and the names of the curves: a row for each quantity, on one scale.

    ``along``: what the axis along is. ``exact``: what the dashed curves are. ``level``: a value of the quantity marked across the panels. ``band``: what the bands are.

    Raises:
        FigureError: the rows differ in their number of panels, a panel has no curve, or bands stand without words for them (or the words without a band).
    """
    if len({len(row.panels) for row in rows}) != 1 or not rows[0].panels:
        raise FigureError(f"every row needs the same number of panels, at least one; here {[len(row.panels) for row in rows]}.")
    curves = [curve for row in rows for panel in row.panels for curve in panel.curves]
    if empty := [panel.title for row in rows for panel in row.panels if not panel.curves]:
        raise FigureError(f"the panels {empty} have no curve: give each at least one, or leave the panel out.")
    if any(curve.band is not None for curve in curves) != bool(band):
        raise FigureError("bands need words that say what they are, and words need a band: give both `band` and the curves' bands, or neither.")
    columns = len(rows[0].panels)
    line = LINE_HEIGHT / POINTS
    head = look.gap_in * 1.5 + (look.title_size + 2 * look.text_size) * line
    fig, axes = plt.subplots(len(rows), columns, figsize=(look.page_width_in, head + len(rows) * look.panel_in), squeeze=False)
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
    one_scale = [panel for row in rows if not row.own_scales for panel in row.panels]
    for row, places in zip(rows, axes, strict=True):
        for panel, ax in zip(row.panels, places, strict=True):
            ax.set_xlim(*_ends(x, [panel] if row.own_scales else one_scale))
            ax.tick_params(labelbottom=row.own_scales or row is rows[-1])
    for ax in axes[-1]:
        ax.set_xlabel(along, fontsize=look.text_size, color=look.ink)
    handles: list[Line2D | Patch] = [Line2D([], [], color=look.ink, lw=look.exact_width, ls=DASHES, label=exact)] if any(curve.exact is not None for curve in curves) else []
    if marked is not None:
        handles.append(Line2D([], [], color=look.grey, lw=look.marked_width, ls=":", marker="o", ms=look.dot_size, mfc=look.grey, mec=look.paper, label=marked.words))
    if band:
        handles.append(Patch(color=look.grey, alpha=look.band_shade, lw=0, label=band))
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
