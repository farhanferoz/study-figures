"""Numbers made of weighted parts, each part with its own spread: the parts, the whole, and where the whole's variance comes from; the truth can be one of them.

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
from matplotlib.patches import Rectangle

from study_figures.checks import FigureError
from study_figures.look import Look, in_its_fonts
from study_figures.network import Words
from study_figures.words import LINE_HEIGHT, POINTS, Ruler, put

ROW = 1.9  # of the text size, the height of a row
BAR = 1.0  # height of a variance's bar, in rows
SWATCH = 1.5  # of the text size, from the start of a square of colour to its words
AIR = 0.06  # of the scale, kept free at both ends of the marks
LEAST_MARKS_IN = 1.5  # inches for the marks, at least
MOST_PLACES = 4  # decimals of a variance, at most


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
    """The parts of one number; the weights are taken as shares of their sum.

    ``source``: lines that say where its numbers come from. ``result``: what the whole is called.
    """

    title: str
    parts: tuple[Part, ...]
    source: tuple[str, ...] = ()
    result: str = "together"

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
class Wording:
    """What the figure calls things: the axis, the parts, the lines over each column, and the two pieces of the variance."""

    quantity: str
    parts: str = "parts:"
    weight: tuple[str, ...] = ("weight",)
    value: tuple[str, ...] = ("dot: value", "bar: standard deviation")
    number: tuple[str, ...] = ()
    variance: tuple[str, ...] = ("variance",)
    inside: str = "inside"
    between: str = "between"
    deviation: str = "standard deviation"

    @property
    def heads(self) -> dict[str, list[Words]]:
        """The lines over each column that has any; those of the variance end with its two pieces."""
        lines = {"label": self.weight, "marks": self.value, "number": self.number, "variance": (*self.variance, self.inside, self.between)}
        return {column: [Words(line) for line in of_it] for column, of_it in lines.items()}


def _places(wholes: Sequence[Whole]) -> int:
    """The fewest decimals at which a reader who adds the printed pieces, and takes the root of their sum, gets what is printed."""

    def adds_up(whole: Whole, places: int) -> bool:
        inside, between, total = (round(v, places) for v in (whole.inside, whole.between, whole.inside + whole.between))
        return round(inside + between, places) == total and f"{math.sqrt(total):.1f}" == f"{whole.deviation:.1f}"

    return next((places for places in range(MOST_PLACES) if all(adds_up(whole, places) for whole in wholes)), MOST_PLACES)


@dataclass(frozen=True)
class _Block:
    """The words of one whole, column by column; its rows are the parts, then the whole."""

    whole: Whole
    look: Look
    places: int
    deviation: str

    @property
    def about(self) -> list[Words]:
        return [Words(self.whole.title, bold=True, size=self.look.heading_size), *(Words(line, self.look.grey) for line in self.whole.source)]

    @property
    def labels(self) -> list[Words]:
        shares = [Words(f"{share:.3f}", part.colour) for share, part in zip(self.whole.shares, self.whole.parts, strict=True)]
        return [*shares, Words(self.whole.result, bold=True)]

    @property
    def marks(self) -> list[tuple[float, float, str]]:
        return [*((p.value, p.deviation, p.colour) for p in self.whole.parts), (self.whole.value, self.whole.deviation, self.look.ink)]

    @property
    def numbers(self) -> list[Words]:
        return [Words(f"{value:.1f} ± {deviation:.1f}", colour, bold=row == len(self.whole.parts)) for row, (value, deviation, colour) in enumerate(self.marks)]

    @property
    def law(self) -> tuple[Words, Words]:
        """The sum of the two pieces, and its root."""
        inside, between, total = (f"{v:.{self.places}f}" for v in (self.whole.inside, self.whole.between, self.whole.inside + self.whole.between))
        return Words(f"{inside} + {between} = {total}"), Words(f"{self.deviation} $\\sqrt{{\\mathbf{{{total}}}}}$ = {self.whole.deviation:.1f}", bold=True)


def _marks(ax: Axes, block: _Block, look: Look) -> None:
    """Every part with its standard deviation, the level of the whole through them, and the whole."""
    ax.plot([block.whole.value] * 2, [-0.5, len(block.whole.parts)], color=look.ink, lw=look.arrow_width, ls=":", zorder=1)
    for row, (value, deviation, colour) in enumerate(block.marks):
        ax.errorbar([value], [row], xerr=[deviation], fmt="o", ms=look.dot_size, color=colour, lw=look.curve_width, capsize=look.dot_size / 2, capthick=look.curve_width)


def _variance(ax: Axes, block: _Block, faces: tuple[str, str], look: Look) -> None:
    """The variance as a bar of its two pieces, their sum over it and the root in the row of the whole."""
    whole, last = block.whole, len(block.whole.parts)
    for size, start, face in zip((whole.inside, whole.between), (0.0, whole.inside), faces, strict=True):
        ax.barh(max(last / 2, 1.0), size, left=start, height=BAR, color=face)
    for row, words in zip((0, last), block.law, strict=True):
        ax.text(0, row, words.text, ha="left", va="center", color=look.ink, fontsize=look.text_size, weight="bold" if words.bold else "normal")


def _columns(blocks: Sequence[_Block], heads: dict[str, list[Words]], look: Look) -> tuple[dict[str, float], dict[str, float]]:
    """Where each column starts and how wide it is, in inches: as wide as its widest words; the marks take what is left of the page.

    Raises:
        FigureError: the words leave no room for the marks.
    """
    ruler = Ruler(look)
    held = {
        "about": [words for block in blocks for words in block.about],
        "label": [words for block in blocks for words in block.labels],
        "marks": [],
        "number": [words for block in blocks for words in block.numbers],
        "variance": [words for block in blocks for words in block.law],
    }
    wide = {column: ruler.area([*words, *([] if column in ("marks", "variance") else heads.get(column, []))])[0] for column, words in held.items()}
    wide["variance"] = max(wide["variance"], ruler.area(heads["variance"])[0] + SWATCH * look.text_size / POINTS)
    needed, free = max(LEAST_MARKS_IN, ruler.area(heads["marks"])[0]), look.page_width_in - 2 * look.gap_in - sum(wide.values()) - look.gap_in * (len(wide) - 1)
    if free < needed:
        raise FigureError(f"the words of the columns leave {free:.1f} inches for the marks, which need {needed:.1f}: shorten {max(wide, key=lambda column: wide[column])!r}.")
    wide["marks"] = free
    starts = look.gap_in + np.cumsum([0.0, *(width + look.gap_in for width in wide.values())])
    return dict(zip(wide, map(float, starts[:-1]), strict=True)), wide


@in_its_fonts
def draw(wholes: Sequence[Whole], title: str, look: Look, wording: Wording, foot: Sequence[Words] = ()) -> Figure:
    """The wholes under each other on one scale: a row for each part and one for the whole, their numbers in columns, and beside them the variance.

    The parts are named once, in their colours, under the title. ``foot``: lines under everything.

    Raises:
        FigureError: the words of the columns leave no room for the marks.
    """
    places, faces = _places(wholes), (look.grey, look.line)
    blocks, ruler, heads = [_Block(whole, look, places, wording.deviation) for whole in wholes], Ruler(look), wording.heads
    left, wide = _columns(blocks, heads, look)
    named = {part.name: part.colour for whole in wholes for part in whole.parts}
    head = [[Words(title, bold=True, size=look.title_size)], [Words(wording.parts), *(Words(name, colour, bold=True) for name, colour in named.items())]]
    below = [[words] for words in foot]
    line, row = LINE_HEIGHT * look.text_size / POINTS, ROW * look.text_size / POINTS
    lines = max(len(words) for words in heads.values())
    first = look.gap_in + sum(ruler.line_height(words) for words in head) + look.gap_in + lines * line + look.gap_in / 2
    tall = [(len(whole.parts) + 1) * row for whole in wholes]
    tops = first + np.cumsum([0.0, *(high + look.gap_in for high in tall)])
    end = tops[-1] - look.gap_in + 2.5 * line  # the numbers and the name of the axis
    page, height = look.page_width_in, end + look.gap_in + sum(ruler.line_height(words) for words in below) + look.gap_in
    fig = plt.figure(figsize=(page, height))

    def write(words: Words, x: float, y: float, ha: str = "left") -> None:
        weight = "bold" if words.bold else "normal"
        fig.text(x / page, 1 - y / height, words.text, ha=ha, va="center", color=words.colour or look.ink, weight=weight, fontsize=ruler.size(words))

    put(fig, head, look.gap_in, look)
    put(fig, below, end + look.gap_in, look)

    def fill(x: float, y: float, across: float, down: float, colour: str) -> None:
        fig.add_artist(Rectangle((x / page, 1 - (y + down) / height), across / page, down / height, color=colour, lw=0, transform=fig.transFigure, zorder=-1))

    square = look.text_size / POINTS
    for column, over in heads.items():
        for up, words in enumerate(reversed(over)):
            y = first - look.gap_in / 2 - (up + 0.5) * line
            if column == "number":  # it ends where its numbers end
                write(words, left[column] + wide[column], y, "right")
            elif column != "variance":
                write(words, left[column] + wide[column] / 2, y, "center")
            elif up < len(faces):  # one of the two pieces, with its colour
                fill(left[column], y - square / 2, square, square, faces[len(faces) - 1 - up])
                write(words, left[column] + SWATCH * square, y)
            else:
                write(words, left[column], y)
    ends = np.array([(value - deviation, value + deviation) for block in blocks for value, deviation, _ in block.marks])
    low, high = ends.min(), ends.max()
    for block, top, tall_in in zip(blocks, tops[:-1], tall, strict=True):
        parts = len(block.whole.parts)
        fill(left["label"] - look.pad_in, top, left["number"] + wide["number"] - left["label"] + 2 * look.pad_in, parts * row, look.ground)
        y = top + row / 2
        for words in block.about:
            write(words, left["about"], y)
            y += line
        for i, (label, number) in enumerate(zip(block.labels, block.numbers, strict=True)):
            write(label, left["label"] + wide["label"], top + (i + 0.5) * row, "right")
            write(number, left["number"] + wide["number"], top + (i + 0.5) * row, "right")
        for name, limits in (("marks", (low - AIR * (high - low), high + AIR * (high - low))), ("variance", (0.0, max(w.inside + w.between for w in wholes)))):
            ax = fig.add_axes((left[name] / page, 1 - (top + tall_in) / height, wide[name] / page, tall_in / height), facecolor="none")
            ax.set(xlim=limits, ylim=(parts + 0.5, -0.5), yticks=[])
            ax.spines[["left", "top", "right"]].set_visible(False)
            if name == "variance":
                ax.axis("off")
                _variance(ax, block, faces, look)
                continue
            _marks(ax, block, look)
            ax.spines["bottom"].set_visible(block is blocks[-1])
            ax.tick_params(axis="x", bottom=block is blocks[-1], labelbottom=block is blocks[-1], labelsize=look.text_size, colors=look.ink)
            if block is blocks[-1]:
                ax.set_xlabel(wording.quantity, fontsize=look.text_size, color=look.ink)
    return fig
