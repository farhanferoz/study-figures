"""Curves along one input, in panels side by side: each with the exact curve behind it, a band if it has one, and one input marked through all panels.

Two numbers for the same thing (stated and real coverage, the errors of two methods) stand against the diagonal, where both are equal.

The difference of two curves can be the thing a figure is about (what one error is lower than another): it is drawn at each place, and the two curves are named where they run.

The caller gives values and names, never a place. All other names stand once, in their colours, in a line under the title, or each at its curve (``names_beside``).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import AxLine, Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

from study_figures.checks import FigureError, refuse_long_foot
from study_figures.look import Look, in_its_fonts
from study_figures.network import Words
from study_figures.words import LINE_HEIGHT, POINTS, Ruler, put

DASHES = (0, (4, 2))  # of an exact curve
CURVE_DASHES = (0, (2.2, 1.1))  # of a curve that is dashed itself, in widths of its line: shorter than an exact one's
PIXELS_APART = 2.0  # between two places at which a line is looked at


class Mark(StrEnum):
    """How the values of a curve are drawn."""

    LINE = "line"
    DOTTED_LINE = "dotted line"  # with a dot at every value, where there are few
    DOTS = "dots"  # a dot for each value and no line, where there are few: one a data set
    CLOUD = "cloud"  # a small dot for each value and no line: single rows, in no order
    RANGE = "range"  # its band alone, one for several curves; the words for the bands name it


HAS_DOTS = (Mark.DOTTED_LINE, Mark.DOTS)


class Spread(StrEnum):
    """How the places stand along the axis. An even one squeezes a steep start into an upright line; the other two spread it."""

    EVEN = "even"
    ROOT = "square root"  # from 0 on
    LOG = "logarithm"  # above 0


@dataclass(frozen=True)
class Curve:
    """Values along the shared input, or at the curve's own places ``along`` (nan: not drawn there).

    ``exact``, the ends of ``band`` and ``deviation``, the half length of its error bars, have the same length. ``part``: what its mark stands for, where one name has
    several curves in a panel (the quiet and the noisy rows of one method); said once under the title.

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
    part: str = ""
    dashed: bool = False  # its line: a second difference beside the colour, for a reader who cannot tell the colours apart

    def __post_init__(self) -> None:
        """Refuses parts of different lengths."""
        low, high = self.band or (None, None)
        parts = {"exact": self.exact, "the lower end of band": low, "the upper end of band": high, "deviation": self.deviation, "along": self.along}
        if wrong := {name: len(part) for name, part in parts.items() if part is not None and len(part) != len(self.values)}:
            raise FigureError(f"curve {self.name!r} has {len(self.values)} values, but {wrong}: give one number for each value (nan where there is none).")


@dataclass(frozen=True)
class Gap:
    """The difference of two curves at each of their places, where they have few: a line between the two values, never a shade, which reads as an area.

    At the place ``at`` its numbers are written out: ``name`` beside the line, with the difference in place of ``{size}`` ("edge {size:.1f}"), and at its ends the two values as
    ``ends`` says ("{:.1f}"; empty: not written). The two curves are named where they run, outside the space between them, and not under the title.

    Raises:
        FigureError: the curves do not stand at the same places, or ``at`` is none of them.
    """

    upper: Curve
    lower: Curve
    name: str
    colour: str
    at: float
    ends: str = ""

    def __post_init__(self) -> None:
        """Refuses two curves whose values have no difference at a place."""
        places = self.upper.along
        if places is None or self.lower.along is None or not np.array_equal(places, self.lower.along):
            raise FigureError(f"the gap {self.name!r} lies between curves at different places: give both the same `along`.")
        if self.at not in places:
            raise FigureError(f"the gap {self.name!r} is named at {self.at:g}, but its curves have values at {places.tolist()}: name it at one of them.")

    @property
    def values(self) -> tuple[float, float]:
        """The values of the lower and of the upper curve at the named place."""
        here = np.asarray(self.upper.along) == self.at
        return float(self.lower.values[here][0]), float(self.upper.values[here][0])


@dataclass(frozen=True)
class Panel:
    """The curves of one panel under its title.

    ``above`` and ``below``: words in the upper left and in the lower right corner, on either side of a diagonal, else in a strip that no curve reaches.
    ``along``: what the axis along is under this panel, where it is something else than under its neighbours.
    """

    title: str
    curves: tuple[Curve, ...]
    above: tuple[Words, ...] = ()
    below: tuple[Words, ...] = ()
    gap: Gap | None = None
    along: str = ""

    @property
    def lines(self) -> tuple[int, int]:
        """How many lines of words need room above and below the curves."""
        named = int(self.gap is not None)
        return max(len(self.above), named), max(len(self.below), named)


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


def _value_at(curve: Curve, place: float) -> float:
    """The value of a curve at a place, on the straight line between its neighbours there."""
    along = np.asarray(curve.along)
    order = np.argsort(along)
    return float(np.interp(place, along[order], curve.values[order]))


def _marker(mark: Mark) -> str:
    """The dots of a mark that has them, in matplotlib's words."""
    return "o" if mark in (*HAS_DOTS, Mark.CLOUD) else ""


def _line(mark: Mark) -> str:
    """The line of a mark that has one, in matplotlib's words."""
    return "" if mark in (Mark.DOTS, Mark.CLOUD, Mark.RANGE) else "-"


def _against_diagonal(rows: Sequence[Row], axes: np.ndarray, look: Look) -> None:
    """One scale along and up, and the line where both are equal: for all panels together, or for each panel of a row with scales of its own."""
    shared = [ax for row, places in zip(rows, axes, strict=True) if not row.own_scales for ax in places]
    alone = [[ax] for row, places in zip(rows, axes, strict=True) if row.own_scales for ax in places]
    for together in ([shared] if shared else []) + alone:
        ends = [end for ax in together for end in (*ax.dataLim.intervalx, *ax.dataLim.intervaly)]
        spare = (max(ends) - min(ends)) * plt.rcParams["axes.xmargin"]
        for ax in together:
            ax.set(xlim=(min(ends) - spare, max(ends) + spare), ylim=(min(ends) - spare, max(ends) + spare))
            ax.axline((min(ends), min(ends)), slope=1, color=look.ink, lw=look.exact_width, ls=DASHES, zorder=2)


def _room_for_words(rows: Sequence[Row], axes: np.ndarray, look: Look) -> None:
    """Stretches every scale up, by the same share, so that the words above and below the curves stand in a strip that no curve reaches."""
    panels = [panel for row in rows for panel in row.panels]
    tall = min(ax.get_position().height for ax in axes.flat) * axes.flat[0].figure.get_figheight() * POINTS
    above, below = (
        (count * look.text_size * LINE_HEIGHT + look.gap_in * POINTS) / tall if count else 0.0 for count in (max(p.lines[0] for p in panels), max(p.lines[1] for p in panels))
    )
    for ax in axes.flat:
        low, high = ax.get_ylim()
        whole = (high - low) / (1.0 - above - below)
        ax.set_ylim(low - below * whole, high + above * whole)


def _name_gap(ax: Axes, gap: Gap, look: Look) -> None:
    """The names of a gap and of its two curves, and the values at its ends, where nothing runs through them. The scale is settled."""
    pad = look.gap_in * POINTS / 2
    low, high = gap.values
    style: dict[str, Any] = {"fontsize": look.text_size, "weight": "bold", "textcoords": "offset points"}
    ax.annotate(gap.name.format(size=high - low), (gap.at, (low + high) / 2), (pad, 0), color=gap.colour, ha="left", va="center", **style)
    first, _ = ax.get_xlim()
    for curve, value, side, end in ((gap.upper, high, 1, np.nanmax), (gap.lower, low, -1, np.nanmin)):
        away = "bottom" if side > 0 else "top"
        if gap.ends:
            ax.annotate(gap.ends.format(value), (gap.at, value), (0, side * pad), color=curve.colour, ha="center", va=away, **style)
        words = ax.annotate(curve.name, (first, 0.0), (pad, side * pad), color=curve.colour, ha="left", va=away, **style)
        until = ax.transData.inverted().transform((words.get_window_extent().x1, 0.0))[0]
        along = np.asarray(curve.along)
        words.xy = (first, end([_value_at(curve, first), _value_at(curve, until), *curve.values[(along >= first) & (along <= until)]]))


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
            style = CURVE_DASHES if curve.dashed and _line(curve.mark) else _line(curve.mark)
            ax.plot(x, curve.values, color=curve.colour, lw=look.curve_width, ms=look.dot_size, zorder=3, marker=_marker(curve.mark), ls=style, gid=curve.name)
        if curve.deviation is not None:
            at = [int(np.argmin(np.abs(x - place))) for place in bars_at]
            bars = ax.errorbar(x[at], curve.values[at], yerr=curve.deviation[at], fmt="none", ecolor=curve.colour, elinewidth=look.arrow_width, capsize=look.dot_size / 2, zorder=3)
            for cap in bars.lines[1]:
                cap.set_gid(curve.name)  # the ends of its bars are its own: its name may stand as close to them as to the curve
        if curve.exact is not None:
            ax.plot(x[order], curve.exact[order], color=look.ink, lw=look.exact_width, ls=DASHES, zorder=4)
        if marked is not None and curve.mark not in (Mark.CLOUD, Mark.RANGE):
            if not np.nanmin(x) <= marked.at <= np.nanmax(x):
                raise FigureError(
                    f"curve {curve.name!r} runs from {np.nanmin(x):g} to {np.nanmax(x):g} and has no value at the marked {marked.at:g}: mark a place that every curve reaches."
                )
            ax.plot([marked.at], [np.interp(marked.at, x[order], curve.values[order])], "o", ms=look.dot_size, color=curve.colour, mec=look.paper, zorder=5, clip_on=False)
    if (gap := panel.gap) is not None:
        ax.vlines(np.asarray(gap.upper.along), gap.lower.values, gap.upper.values, color=gap.colour, lw=look.edge_width, zorder=2)
    if marked is not None:
        ax.axvline(marked.at, color=look.grey, lw=look.marked_width, ls=":", zorder=2)
    for lines, corner, side, up in ((panel.above, (0.0, 1.0), "left", False), (panel.below, (1.0, 0.0), "right", True)):
        for i, words in enumerate(reversed(lines) if up else lines):
            inset = look.gap_in * POINTS / 2  # from the panel's edges
            place = (-inset if up else inset, (1 if up else -1) * (inset + i * look.text_size * LINE_HEIGHT))
            ax.annotate(
                words.text,
                corner,
                place,
                xycoords="axes fraction",
                textcoords="offset points",
                color=words.colour or look.ink,
                weight="bold" if words.bold else "normal",
                fontsize=words.size or look.text_size,
                ha=side,
                va="bottom" if up else "top",
            )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=look.text_size, colors=look.ink)


def _colour_of(curves: Sequence[Curve], look: Look) -> str:
    """The colour of a mark in the line of words under the title: that of the curves which have it, or grey where it stands for curves of several colours."""
    found = {curve.colour for curve in curves}
    return found.pop() if len(found) == 1 else look.grey


def _named_above(rows: Sequence[Row]) -> dict[str, str]:
    """The names under the title and their colours: those of all curves but the ends of a gap, which are named where they run."""
    return {
        curve.name: curve.colour
        for row in rows
        for panel in row.panels
        for curve in panel.curves
        if curve.mark is not Mark.RANGE and not (panel.gap and (curve is panel.gap.upper or curve is panel.gap.lower))
    }


def _paths(ax: Axes) -> list[tuple[str | None, np.ndarray]]:
    """Every line of a panel, with the name of its curve if it is one, as places on the page, in pixels, close enough to each other that no word fits between two."""
    found = []
    for line in ax.lines:
        ends = np.array(ax.get_xlim())
        xy = np.column_stack([ends, ends]) if isinstance(line, AxLine) else line.get_xydata()  # the only such line is the diagonal
        placed = (ax.transData if isinstance(line, AxLine) else line.get_transform()).transform(np.asarray(xy, dtype=float))
        placed = placed[np.isfinite(placed).all(axis=1)]
        if len(placed) > 1:
            steps = [np.linspace(a, b, max(int(np.linalg.norm(b - a) / PIXELS_APART), 2)) for a, b in itertools.pairwise(placed)]
            placed = np.concatenate(steps)
        found.append((line.get_gid(), placed))
    return found


def _away(box: Bbox, path: np.ndarray) -> float:
    """How far a line stays from a box, in pixels; 0: it runs through it."""
    outside = np.maximum(np.maximum(np.array([box.x0, box.y0]) - path, path - np.array([box.x1, box.y1])), 0.0)
    return float(np.linalg.norm(outside, axis=1).min()) if len(path) else np.inf


def _names_beside(ax: Axes, panel: Panel, look: Look) -> None:
    """Each curve's name just above or below it, in its colour, where the other lines and words of the panel are farthest. The scale is settled.

    Raises:
        FigureError: a name has no free place at its curve.
    """
    pad, frame = look.pad_in * ax.figure.dpi, ax.get_window_extent()
    taken, paths = [words.get_window_extent() for words in ax.texts], _paths(ax)
    start = (ax.get_xlim()[0], ax.get_ylim()[0])
    for curve in panel.curves:
        if curve.mark is Mark.RANGE:
            continue
        words = ax.text(*start, curve.name, color=curve.colour, weight="bold", fontsize=look.text_size, ha="center", va="center", zorder=5)
        size = words.get_window_extent()
        own = next(path for name, path in paths if name == curve.name)
        best, place = 0.0, None
        for share, side in itertools.product(look.name_places, (1, -1)):
            x = frame.x0 + share * frame.width
            near = own[np.abs(own[:, 0] - x) <= size.width / 2, 1]
            if not len(near):
                continue
            y = (near.max() if side > 0 else near.min()) + side * (pad + size.height / 2)
            box = Bbox.from_bounds(x - size.width / 2, y - size.height / 2, size.width, size.height)
            if box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1 or any(box.overlaps(other) for other in taken):
                continue
            free = min((_away(box, path) for name, path in paths if name != curve.name), default=np.inf)
            if free > max(best, pad):
                best, place = free, (x, y, box)
        if place is None:
            raise FigureError(
                f"the name {curve.name!r} has no free place at its curve in the panel {panel.title!r}: shorten it, give the panel more height (panel_in), or name the curves above."
            )
        right, up = ax.transData.inverted().transform(place[:2])  # in the data's units, which hold at every resolution
        words.set_position((float(right), float(up)))
        taken.append(place[2])


def _names(fig: Figure, colours: Mapping[str, str], top: float, look: Look) -> None:
    """The names in one centred line, each in its colour; ``top`` in inches from the upper edge."""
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
                        | ({"part": curve.part} if curve.part else {})
                        | places
                        | {"exact": np.nan if curve.exact is None else curve.exact}
                    )
                )
    return pd.concat(parts, ignore_index=True)


def _ends(x: np.ndarray, panels: Sequence[Panel]) -> tuple[float, float]:
    """The first and the last place at which the curves of some panels stand."""
    places = np.concatenate([x if curve.along is None else curve.along for panel in panels for curve in panel.curves])
    return float(np.nanmin(places)), float(np.nanmax(places))


def _dots_apart(ax: Axes, curves: Sequence[Curve], shared: np.ndarray, look: Look) -> None:
    """A small dot on each value of a line that stands apart from both neighbours, where an uneven axis draws the steps wide: what lies between is not measured."""
    room = 2 * look.cloud_dot / POINTS * ax.figure.dpi  # two dots' width
    for curve in curves:
        if curve.mark is not Mark.LINE:
            continue
        x = shared if curve.along is None else curve.along
        steps = np.hypot(*np.diff(ax.transData.transform(np.column_stack([x, curve.values])), axis=0).T)
        alone = np.minimum(np.concatenate([[np.inf], steps]), np.concatenate([steps, [np.inf]])) > room
        ax.plot(x[alone], curve.values[alone], "o", ms=look.cloud_dot, color=curve.colour, zorder=3, clip_on=False)


def _spread_out(ax: Axes, first: float, last: float, spread: Spread) -> None:
    """The axis along from ``first`` to ``last``, spread as a square root or a logarithm."""
    if first < 0 or (spread is Spread.LOG and first == 0):
        raise FigureError(f"an axis spread as a {spread} has no place for {first:g}: leave it out, or choose another spread (0 stands on a square root's).")
    if spread is Spread.LOG:
        ax.set_xscale("log")
    else:
        ax.set_xscale("function", functions=(lambda places: np.sqrt(np.clip(places, 0, None)), np.square))
    ax.set_xlim(first, last)


@in_its_fonts
def draw(
    x: np.ndarray,
    rows: Sequence[Row],
    title: str,
    look: Look,
    along: str,
    marked: Marked | None = None,
    exact: str = "exact",
    level: Level | None = None,
    band: str = "",
    diagonal: str = "",
    foot: Sequence[Words] = (),
    one_scale_up: bool = False,
    named: Mapping[float, str] | None = None,
    names_beside: bool = False,
    bars_at: Sequence[float] = (),
    spread: Spread = Spread.EVEN,
) -> Figure:
    """The panels under a title and the names of the curves: a row for each quantity, on one scale.

    ``along``: what the axis along is. ``exact``: what the dashed curves are. ``level``: a value of the quantity marked across the panels. ``band``: what the bands are.
    ``diagonal``: what it means that the value equals its place along the axis; both axes then have one scale, and the line where they are equal is drawn.
    ``foot``: lines of words below the panels. ``one_scale_up``: rows of the same quantity share their scale too, so that they can be held against each other.
    ``named``: names of places along the axis, shown there instead of numbers. ``names_beside``: each curve is named where it runs, in every panel, and not under the title.
    ``bars_at``: places along the axis where the curves that have a deviation get their error bars. ``spread``: how the places stand along
    the axis; ``along`` says so if they do not stand evenly.

    Raises:
        FigureError: a place cannot stand on an axis of this ``spread``, or the diagonal stands on an uneven one;
            the rows differ in their number of panels, a panel has no curve, bands stand without words for them (or the words without a band), one mark stands
            for two parts, exact curves, which are dashed too, stand beside the diagonal, or the foot is too long to be read.
    """
    if len({len(row.panels) for row in rows}) != 1 or not rows[0].panels:
        raise FigureError(f"every row needs the same number of panels, at least one; here {[len(row.panels) for row in rows]}.")
    curves = [curve for row in rows for panel in row.panels for curve in panel.curves]
    if empty := [panel.title for row in rows for panel in row.panels if not panel.curves]:
        raise FigureError(f"the panels {empty} have no curve: give each at least one, or leave the panel out.")
    if any(curve.band is not None for curve in curves) != bool(band):
        raise FigureError("bands need words that say what they are, and words need a band: give both `band` and the curves' bands, or neither.")
    if diagonal and spread is not Spread.EVEN:
        raise FigureError("the line where both axes are equal is straight on even axes only: leave out the diagonal or the spread.")
    if diagonal and any(curve.exact is not None for curve in curves):
        raise FigureError("exact curves and the diagonal are both dashed, so a reader could not tell them apart: leave one of them out.")
    parts = {(curve.mark, curve.part) for curve in curves if curve.part}
    if len({mark for mark, _ in parts}) < len(parts):
        raise FigureError(f"one mark stands for several parts, {sorted(part for _, part in parts)}: give each part a mark of its own.")
    columns = len(rows[0].panels)
    refuse_long_foot(foot, look)
    line, names = LINE_HEIGHT / POINTS, {} if names_beside else _named_above(rows)
    under_title = bool(names) + bool(parts or band or diagonal or marked is not None or level is not None or any(curve.exact is not None for curve in curves))
    head = look.gap_in * 1.5 + (look.title_size + under_title * look.text_size) * line
    below_panels = sum(Ruler(look).height(words) for words in foot) + (look.gap_in / 2 if foot else 0.0)
    fig, axes = plt.subplots(len(rows), columns, figsize=(look.page_width_in, head + len(rows) * look.panel_in + below_panels), squeeze=False)
    titles = {panel.title for panel in rows[0].panels}
    for row, places in zip(rows, axes, strict=True):
        for panel, ax in zip(row.panels, places, strict=True):
            draw_panel(ax, x, panel, marked, look, bars_at)
            if row is rows[0] or panel.title not in titles:  # a column is named once
                ax.set_title(panel.title, fontsize=look.heading_size, weight="bold", color=look.ink)
            if level is not None:
                ax.axhline(level.at, color=look.ink, lw=look.exact_width, ls=":", zorder=2)
        places[0].set_ylabel(row.quantity, fontsize=look.text_size, color=look.ink)
    up = [(row, [ax.get_ylim() for ax in places]) for row, places in zip(rows, axes, strict=True)]  # read before any of them is changed
    for row, places in zip(rows, axes, strict=True):
        if not row.own_scales:
            alike = [end for other, ends in up if other is row or (one_scale_up and not other.own_scales and other.quantity == row.quantity) for end in ends]
            for ax in places:
                ax.set_ylim(min(low for low, _ in alike), max(high for _, high in alike))
                ax.tick_params(labelleft=ax is places[0])
    one_scale = [panel for row in rows if not row.own_scales for panel in row.panels]
    if diagonal:
        _against_diagonal(rows, axes, look)
    for row, places in zip(rows, axes, strict=True):
        for panel, ax in zip(row.panels, places, strict=True):
            if not diagonal:
                along_here = [panel] if row.own_scales else one_scale
                first, last = _ends(x, along_here)
                spare = (last - first) * plt.rcParams["axes.xmargin"] if any(of.gap or curve.mark in HAS_DOTS for of in along_here for curve in of.curves) else 0.0  # no dot is cut
                if spread is Spread.EVEN:
                    ax.set_xlim(first - spare, last + spare)
                else:
                    _spread_out(ax, first, last, spread)
            if named is not None:
                ax.set_xticks(list(named), list(named.values()))
            if panel.along or row is rows[-1]:
                ax.set_xlabel(panel.along or along, fontsize=look.text_size, color=look.ink)
    handles: list[Line2D | Patch] = [Line2D([], [], color=look.ink, lw=look.exact_width, ls=DASHES, label=exact)] if any(curve.exact is not None for curve in curves) else []
    if diagonal:
        handles.append(Line2D([], [], color=look.ink, lw=look.exact_width, ls=DASHES, label=diagonal))
    handles += [Line2D([], [], color=look.grey, lw=look.curve_width, ms=look.dot_size, label=part, marker=_marker(mark), ls=_line(mark)) for mark, part in sorted(parts)]
    if marked is not None:
        dot = _colour_of([curve for curve in curves if curve.mark not in (Mark.CLOUD, Mark.RANGE)], look)
        handles.append(Line2D([], [], color=look.grey, lw=look.marked_width, ls=":", marker="o", ms=look.dot_size, mfc=dot, mec=look.paper, label=marked.words))
    if band:
        handles.append(Patch(color=_colour_of([curve for curve in curves if curve.band is not None], look), alpha=look.band_shade, lw=0, label=band))
    if level is not None:
        handles.append(Line2D([], [], color=look.ink, lw=look.exact_width, ls=":", label=level.words))
    height = fig.get_figheight()
    fig.text(0.5, 1 - look.gap_in / 2 / height, title, fontsize=look.title_size, weight="bold", color=look.ink, ha="center", va="top")
    below = look.gap_in / 2 + look.title_size * line
    if names:
        _names(fig, names, below, look)
        below += look.text_size * line
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - below / height), ncol=len(handles), frameon=False, fontsize=look.text_size, borderpad=0)
    put(fig, [[words] for words in foot], height - below_panels, look)
    inside = (look.edge_in / look.page_width_in, below_panels / height, 1 - look.edge_in / look.page_width_in, 1 - head / height)
    fig.tight_layout(rect=inside)
    if not diagonal:  # there the corners on either side of the line are free, and both axes keep one scale
        _room_for_words(rows, axes, look)
        fig.tight_layout(rect=inside)  # a longer scale can have wider numbers
    for row, places in zip(rows, axes, strict=True):
        for panel, ax in zip(row.panels, places, strict=True):
            if panel.gap is not None:
                _name_gap(ax, panel.gap, look)
            if names_beside:
                _names_beside(ax, panel, look)
            if spread is not Spread.EVEN:
                _dots_apart(ax, panel.curves, x, look)
    return fig
