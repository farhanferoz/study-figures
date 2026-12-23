"""How a number follows from weighted parts, in four steps, side by side for several ways to get it and each beside the truth.

The weight of each part along an input; its value there with its standard deviation; at one input, the law of the number inside each part; all parts together.
The whole follows from the parts by the law of total variance; it is calculated here and never given.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from study_figures.checks import FigureError, refuse_long_foot
from study_figures.curves import DASHES, Marked, Panel, draw_panel
from study_figures.look import Look, in_its_fonts
from study_figures.network import Words
from study_figures.words import LINE_HEIGHT, POINTS, Ruler, put

ROW = 1.75  # of the text size, the height of a row
OVER = 1.62  # of the highest density, the height of its panel: the numbers of each part stand above its curve
TAIL = 0.01  # of the highest density: where every law stays below it, the tails are not drawn
MOST_PLACES = 4  # decimals of a variance, at most


@dataclass(frozen=True)
class Part:
    """A value with its standard deviation; ``weight``: its share of the whole; ``law``: places along the value (first row) and the density there, of area one."""

    name: str
    value: float
    deviation: float
    weight: float
    colour: str
    law: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class Whole:
    """The parts of one number; the weights are taken as shares of their sum. ``of_values``, ``of_laws``: lines that say where the values and the laws of its parts come from."""

    title: str
    parts: tuple[Part, ...]
    of_values: tuple[str, ...] = ()
    of_laws: tuple[str, ...] = ()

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


@dataclass(frozen=True)
class Along:
    """The parts along an input, a panel for each whole: their weights, and their values with error bars at ``bars_at``; ``marked``: the input the rest of the figure is read at."""

    x: np.ndarray
    weights: tuple[Panel, ...]
    values: tuple[Panel, ...]
    axis: str
    marked: Marked
    bars_at: tuple[float, ...]


@dataclass(frozen=True)
class Wording:
    """What the figure calls things. ``steps``: a line over each of the four steps; ``weight``: the symbol; ``weights``, ``values``: the upright axes of the first two steps."""

    quantity: str
    steps: tuple[str, str, str, str]
    parts: str = "parts:"
    key: tuple[str, ...] = ("dashed and grey: the truth",)
    weight: str = "p"
    weights: str = "weight"
    values: str = "value"
    whole: str = "together"
    inside: str = "inside"
    between: str = "between"


def _places(wholes: Sequence[Whole]) -> int:
    """The fewest decimals at which a reader who adds the printed pieces, and takes the root of their sum, gets what is printed."""

    def adds_up(whole: Whole, places: int) -> bool:
        inside, between, total = (round(v, places) for v in (whole.inside, whole.between, whole.inside + whole.between))
        return round(inside + between, places) == total and f"{math.sqrt(total):.1f}" == f"{whole.deviation:.1f}"

    return next((places for places in range(MOST_PLACES) if all(adds_up(whole, places) for whole in wholes)), MOST_PLACES)


@dataclass
class _Page:
    """Places axes and words on a page, in inches from its upper left corner."""

    fig: Figure
    look: Look
    ruler: Ruler

    def axes(self, left: float, top: float, across: float, down: float) -> Axes:
        page, height = self.fig.get_size_inches()
        ax = self.fig.add_axes((left / page, 1 - (top + down) / height, across / page, down / height), facecolor="none")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=self.look.text_size, colors=self.look.ink)
        return ax

    def write(self, words: Words, x: float, y: float, ha: str = "left") -> None:
        page, height = self.fig.get_size_inches()
        weight = "bold" if words.bold else "normal"
        self.fig.text(x / page, 1 - y / height, words.text, ha=ha, va="center", color=words.colour or self.look.ink, weight=weight, fontsize=self.ruler.size(words))


def _said(ax: Axes, x: float, y: float, words: str, colour: str, look: Look, ha: str = "left", bold: bool = False) -> None:
    """Words at a value and a row."""
    ax.text(x, y, words, ha=ha, va="center", color=colour, fontsize=look.text_size, weight="bold" if bold else "normal")


def _laws(ax: Axes, whole: Whole, true: np.ndarray, high: float, wording: Wording, look: Look) -> None:
    """The law of each part, its area the weight, with its numbers above it, and over them the true law of the number."""
    left, right = ax.get_xlim()
    for part, share in zip(whole.parts, whole.shares, strict=True):
        ax.fill_between(part.law[0], share * part.law[1], color=part.colour, alpha=look.band_shade, lw=0, zorder=1)
        ax.plot(part.law[0], share * part.law[1], color=part.colour, lw=look.curve_width, zorder=3)
        middle = (max(part.law[0][0], left) + min(part.law[0][-1], right)) / 2
        for height, words in ((0.9, f"${wording.weight}$ = {share:.3f}"), (0.74, f"{part.value:.1f} ± {part.deviation:.1f}")):
            _said(ax, middle, height * OVER * high, words, part.colour, look, "center")
    ax.plot(*true, color=look.ink, lw=look.exact_width, ls=DASHES, zorder=4)
    ax.set(ylim=(0, OVER * high), yticks=[])


def _together(ax: Axes, whole: Whole, true: Whole, places: int, wording: Wording, look: Look) -> None:
    """The whole and the truth: value and standard deviation as a dot with its bar, in numbers, and the variance as the sum it is."""
    (left, right), rows = ax.get_xlim(), ((wording.whole, whole, look.ink), (true.title.lower(), true, look.grey))
    for row, (name, one, colour) in enumerate(rows):
        ax.errorbar([one.value], [row], xerr=[one.deviation], fmt="o", ms=look.dot_size, color=colour, lw=look.curve_width, capsize=look.dot_size / 2, capthick=look.curve_width)
        _said(ax, left, row, name, colour, look, bold=row == 0)
        _said(ax, right, row, f"{one.value:.1f} ± {one.deviation:.1f}", colour, look, "right", bold=row == 0)
        inside, between, total = (f"{v:.{places}f}" for v in (one.inside, one.between, one.inside + one.between))
        sums = f"{inside} {wording.inside} + {between} {wording.between} = {total},  $\\sqrt{{{total}}}$ = {one.deviation:.1f}"
        _said(ax, left, row + len(rows), sums, colour, look)
    ax.set(ylim=(2 * len(rows) - 0.5, -0.5))
    ax.axis("off")


@in_its_fonts
def draw(wholes: Sequence[Whole], true: Whole, law: np.ndarray, along: Along, title: str, look: Look, wording: Wording, foot: Sequence[Words] = ()) -> Figure:
    """The wholes side by side, in four steps under each other, each beside the truth.

    ``true``: the truth in the same parts; ``law``: its law as a whole (places and density). The parts are named once, in their colours, under the title.

    Raises:
        FigureError: ``along`` has not one panel of weights and one of values for each whole, or the foot is too long to be read.
    """
    refuse_long_foot(foot, look)
    if not len(along.weights) == len(along.values) == len(wholes):
        raise FigureError(f"every whole needs its panels along the input: {len(wholes)} wholes, {len(along.weights)} panels of weights, {len(along.values)} of values.")
    ruler, line, row = Ruler(look), LINE_HEIGHT * look.text_size / POINTS, ROW * look.text_size / POINTS
    named = {part.name: part.colour for whole in wholes for part in whole.parts}
    head = [
        [Words(title, bold=True, size=look.title_size)],
        [Words(wording.parts), *(Words(name, colour, bold=True) for name, colour in named.items())],
        *([Words(words, look.grey)] for words in wording.key),
    ]
    below = [[words] for words in foot]
    # what stands under each other, in inches: a step is its line, the words under it, its panel and the axis under that
    panel, axis, gap, over = look.panel_in * 0.6, 2.6 * line, look.gap_in, 1.25 * line
    under = {"two": max(len(whole.of_values) for whole in wholes) * line, "three": max(len(whole.of_laws) for whole in wholes) * line}
    sizes = {"names": 1.2 * line, "one": over + panel + axis, "two": over + under["two"] + panel + axis, "three": over + under["three"] + panel + axis, "four": over + 4 * row}
    tops, y = {}, gap + sum(ruler.line_height(words) for words in head) + gap / 2
    for name, tall in sizes.items():
        tops[name] = y
        y += tall + gap
    page = look.page_width_in
    fig = plt.figure(figsize=(page, y + sum(ruler.line_height(words) for words in below) + gap / 2))
    put(fig, head, gap, look)
    put(fig, below, y, look)
    on, side = _Page(fig, look, ruler), 4 * line  # the side holds the numbers and the name of an upright axis
    wide = (page - side - gap - 2 * gap * (len(wholes) - 1)) / len(wholes)
    for name, words in zip(("one", "two", "three", "four"), wording.steps, strict=True):
        on.write(Words(words, bold=True), gap, tops[name] + line / 2)
    weighted = [np.stack([part.law[0], share * part.law[1]]) for whole in wholes for share, part in zip(whole.shares, whole.parts, strict=True)]
    high = max(float(found[1].max()) for found in (law, *weighted))
    seen = np.concatenate([found[0][found[1] >= TAIL * high] for found in (law, *weighted)])
    ends = float(seen.min()), float(seen.max())
    spread = np.concatenate([c.values + sign * (0.0 if c.deviation is None else c.deviation) for p in along.values for c in p.curves for sign in (-1, 1)])
    places = _places([*wholes, true])
    for i, whole in enumerate(wholes):
        left = side + i * (wide + 2 * gap)
        on.write(Words(whole.title, bold=True, size=look.heading_size), left + wide / 2, tops["names"] + line / 2, "center")
        for name, lines in (("two", whole.of_values), ("three", whole.of_laws)):
            for down, words in enumerate(lines):
                on.write(Words(words, look.grey), left + wide / 2, tops[name] + over + (down + 0.5) * line, "center")
        first, second = on.axes(left, tops["one"] + over, wide, panel), on.axes(left, tops["two"] + over + under["two"], wide, panel)
        draw_panel(first, along.x, along.weights[i], along.marked, look)
        draw_panel(second, along.x, along.values[i], along.marked, look, along.bars_at)
        first.set_ylim(0, 1.02)
        second.set_ylim(np.nanmin(spread), np.nanmax(spread))
        for ax, name in ((first, wording.weights), (second, wording.values)):
            ax.set_xlim(along.x[0], along.x[-1])
            ax.set_xlabel(along.axis, fontsize=look.text_size, color=look.ink)
            ax.set_ylabel(name if i == 0 else "", fontsize=look.text_size, color=look.ink)
            ax.tick_params(labelleft=i == 0)
        third = on.axes(left, tops["three"] + over + under["three"], wide, panel)
        third.set_xlim(*ends)
        _laws(third, whole, law, high, wording, look)
        third.set_xlabel(f"{wording.quantity} at {along.marked.words}", fontsize=look.text_size, color=look.ink)
        third.set_ylabel("density" if i == 0 else "", fontsize=look.text_size, color=look.ink)
        fourth = on.axes(left, tops["four"] + over, wide, 4 * row)
        fourth.set_xlim(*ends)
        _together(fourth, whole, true, places, wording, look)
    return fig
