"""One number made of weighted parts, each with its own spread: the parts, the whole beside the truth, and where the whole's variance comes from.

The whole follows from the parts by the law of total variance; it is calculated here and never given.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from study_figures.checks import FigureError
from study_figures.curves import DASHES
from study_figures.look import Look, in_its_fonts
from study_figures.words import LINE_HEIGHT, POINTS

APART = 1.7  # steps from the parts to the whole and on to the truth; the parts stand one step apart
BAR = 0.56  # height of a bar, in rows
ROOM = 0.22  # of a scale, kept free for the numbers beside its marks


@dataclass(frozen=True)
class Part:
    """A value with its standard deviation; ``weight``: its share of the whole."""

    name: str
    value: float
    deviation: float
    weight: float
    colour: str


@dataclass(frozen=True)
class Whole:
    """The parts of one number; the weights are taken as shares of their sum."""

    title: str
    parts: tuple[Part, ...]

    def __post_init__(self) -> None:
        """Refuses weights and deviations that make no whole.

        Raises:
            FigureError: a weight or deviation is negative, or no part has weight.
        """
        if min((min(p.weight, p.deviation) for p in self.parts), default=-1.0) < 0 or not sum(p.weight for p in self.parts) > 0:
            raise FigureError(f"{self.title!r}: weights and standard deviations are 0 or more, and at least one part has weight.")

    @property
    def shares(self) -> np.ndarray:
        """The weights, adding up to one."""
        weights = np.array([p.weight for p in self.parts])
        shares: np.ndarray = weights / weights.sum()
        return shares

    @property
    def value(self) -> float:
        """The weighted average of the parts."""
        return float(self.shares @ [p.value for p in self.parts])

    @property
    def inside(self) -> float:
        """The variance inside the parts, averaged with their weights."""
        return float(self.shares @ [p.deviation**2 for p in self.parts])

    @property
    def between(self) -> float:
        """The variance of the parts' values around the whole."""
        return float(self.shares @ [(p.value - self.value) ** 2 for p in self.parts])

    @property
    def deviation(self) -> float:
        """The standard deviation of the whole."""
        return math.sqrt(self.inside + self.between)


def _values(ax: Axes, whole: Whole, true: tuple[float, float], look: Look) -> None:
    """Every part with its standard deviation and weight, then the whole and the truth, on one scale."""
    marks = [(p.name, p.value, p.deviation, p.colour) for p in whole.parts]
    marks += [("together", whole.value, whole.deviation, look.ink), ("true", *true, look.grey)]
    known = len(whole.parts)
    places = np.concatenate([np.arange(known), known - 1 + APART * np.arange(1, len(marks) - known + 1)])
    for at, (_, value, deviation, colour) in zip(places, marks, strict=True):
        ax.errorbar([at], [value], yerr=[deviation], fmt="o", ms=look.dot_size, color=colour, lw=look.curve_width, capsize=look.dot_size / 2, capthick=look.curve_width)
        ax.annotate(
            f"{value:.1f} ± {deviation:.1f}",
            (at, value + deviation),
            (0, look.dot_size),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=colour,
            fontsize=look.text_size,
        )
    ax.axvline((places[known - 1] + places[known]) / 2, color=look.line, lw=look.arrow_width)
    weights = [f"weight\n{share:.3f}" for share in whole.shares] + ["", ""]
    ax.set_xticks(places, [f"{name}\n{weight}" for (name, *_), weight in zip(marks, weights, strict=True)], fontsize=look.text_size, color=look.ink)
    ax.set_xlim(-0.6, places[-1] + APART / 2)
    ax.set_title(whole.title, fontsize=look.heading_size, weight="bold", color=look.ink, pad=look.heading_size)
    ax.tick_params(axis="x", length=0)
    ax.margins(y=ROOM)


def _variances(ax: Axes, wholes: Sequence[Whole], true: float, names: tuple[str, str], look: Look) -> None:
    """The variance of each whole as a bar of two pieces, against the true variance."""
    faces, inks = (look.grey, look.line), (look.paper, look.ink)
    for row, whole in enumerate(wholes):
        for size, start, face, ink in zip((whole.inside, whole.between), (0.0, whole.inside), faces, inks, strict=True):
            ax.barh(row, size, left=start, height=BAR, color=face)
            ax.text(start + size / 2, row, f"{size:.1f}", ha="center", va="center", color=ink, fontsize=look.text_size)
        total = whole.inside + whole.between
        ax.text(total, row, f"  = {total:.1f} = {whole.deviation:.1f}²", ha="left", va="center", color=look.ink, fontsize=look.text_size, weight="bold")
    ax.legend(
        handles=[Patch(color=face, label=name) for face, name in zip(faces, names, strict=True)],
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=len(names),
        borderaxespad=0,
        frameon=False,
        fontsize=look.text_size,
    )
    ax.axvline(true, color=look.ink, lw=look.exact_width, ls=DASHES)
    ax.text(true, -0.62, f"true: {true:.1f} = {math.sqrt(true):.1f}²", ha="center", va="bottom", color=look.ink, fontsize=look.text_size)
    ax.set_yticks(range(len(wholes)), [w.title for w in wholes], fontsize=look.text_size, color=look.ink)
    ax.set_ylim(len(wholes) - 0.5, -0.6)
    ax.set_xlim(0, (1 + ROOM) * max(true, *(w.inside + w.between for w in wholes)))
    ax.tick_params(axis="y", length=0)


@in_its_fonts
def draw(wholes: Sequence[Whole], true: tuple[float, float], title: str, look: Look, quantity: str, names: tuple[str, str]) -> Figure:
    """The wholes side by side with their parts, and below them their variances as bars.

    ``true``: the true value and standard deviation. ``names``: what to call the variance inside the parts and that between them.
    """
    heading = LINE_HEIGHT * look.title_size / POINTS + look.gap_in
    fig = plt.figure(figsize=(look.page_width_in, heading + 2 * look.panel_in))
    grid = fig.add_gridspec(2, len(wholes), height_ratios=(1.5, 1.0))
    above = [fig.add_subplot(grid[0, 0])]
    above += [fig.add_subplot(grid[0, i], sharey=above[0]) for i in range(1, len(wholes))]
    for ax, whole in zip(above, wholes, strict=True):
        _values(ax, whole, true, look)
    above[0].set_ylabel(quantity, fontsize=look.text_size, color=look.ink)
    below = fig.add_subplot(grid[1, :])
    _variances(below, wholes, true[1] ** 2, names, look)
    below.set_xlabel(f"variance of {quantity}", fontsize=look.text_size, color=look.ink)
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=look.text_size, colors=look.ink)
    height = fig.get_figheight()
    fig.text(0.5, 1 - look.gap_in / 2 / height, title, fontsize=look.title_size, weight="bold", color=look.ink, ha="center", va="top")
    side = look.edge_in / look.page_width_in
    fig.tight_layout(rect=(side, 0, 1 - side, 1 - heading / height))
    return fig
