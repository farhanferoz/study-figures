"""Results in rows: each a bar with its number and its error, in groups, and in every group the value that would be right.

A bar runs from the right value to the result, so its length is how far off the result is. Where every error is longer than that, a dot stands in place of the bar.
The caller gives names and numbers, never a place.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from study_figures.checks import FigureError, refuse_long_foot
from study_figures.curves import DASHES
from study_figures.look import Look, in_its_fonts
from study_figures.network import Words
from study_figures.words import LINE_HEIGHT, POINTS, Ruler, put

ROW = 1.75  # of the text size, the height of a row
APART = 1.25  # of a row, between two groups: the numbers of the upper one's axis stand there
THICK = 0.6  # of a row, a bar
NO_NAME = "some groups have a guide: say in `guide` which method it is."
BESIDE = 0.03  # of the range of the values, kept free beyond a result at the end


@dataclass(frozen=True)
class Found:
    """One result: its value, its number as the figure says it, and the half length of its error bar (a standard error, a standard deviation) if it has one."""

    value: float
    said: str
    error: float | None = None

    def __post_init__(self) -> None:
        """Refuses a result that would leave its row empty without a word."""
        if not math.isfinite(self.value) or (self.error is not None and not (math.isfinite(self.error) and self.error >= 0.0)):
            raise FigureError(f"the result {self.said!r} has the value {self.value} and the error {self.error}: give finite numbers, the error 0 or more, or None if it has none.")


@dataclass(frozen=True)
class Entry:
    """What one method gave, a result for each column; None: it has none there, and the figure says so."""

    name: str
    found: tuple[Found | None, ...]
    colour: str
    bold: bool = False


@dataclass(frozen=True)
class Group:
    """The rows of one case under its name; ``right``: the value that would be right in it, one for each column; ``note``: grey words after the name.

    ``guide``: what a method without a row of its own gave, one value for each column (None: it has none there), drawn as a thin line behind the rows.
    """

    name: str
    entries: tuple[Entry, ...]
    right: tuple[float, ...]
    note: str = ""
    guide: tuple[float | None, ...] = ()

    def __post_init__(self) -> None:
        """Refuses a guide that would be left out of its panel without a word."""
        if not all(value is None or math.isfinite(value) for value in self.guide):
            raise FigureError(f"{self.name!r}: its guide is {self.guide}: give finite numbers, or None where the method has none.")

    def guide_at(self, column: int) -> float | None:
        """The guide's value in one column, if it has one."""
        return self.guide[column] if self.guide else None


@dataclass(frozen=True)
class Column:
    """One quantity on its own axis. Columns of the same quantity have axes of the same length, so that their bars can be compared."""

    quantity: str
    title: str = ""


def _said(found: Found | None, absent: str) -> str:
    """The number of a result as the figure says it, or why there is none."""
    return absent if found is None else found.said


def _named(group: Group, guide: str) -> Iterator[tuple[str, tuple[Found | None, ...]]]:
    """The results of a group by the name of their method, the guide's last.

    Raises:
        FigureError: a guide without a name.
    """
    yield from ((entry.name, entry.found) for entry in group.entries)
    if group.guide:
        if not guide:
            raise FigureError(NO_NAME)
        yield guide, tuple(None if value is None else Found(value, "") for value in group.guide)


def table(groups: Sequence[Group], columns: Sequence[Column], guide: str = "") -> pd.DataFrame:
    """Every plotted value, a line for each result; ``guide``: the name of the method that is drawn as a line, as in `draw`."""
    return pd.DataFrame(
        {"group": group.name, "name": name, "quantity": " ".join(f"{column.title} {column.quantity}".split()), "value": found.value, "error": found.error, "right": right}
        for group in groups
        for name, results in _named(group, guide)
        for column, found, right in zip(columns, results, group.right, strict=True)
        if found is not None
    )


def _limits(groups: Sequence[Group], columns: Sequence[Column]) -> list[tuple[float, float]]:
    """The range of each column's axis: every right value, and as far beyond them on both sides as the results (and guides) of any column of the same quantity go with their errors.

    So those columns have axes of the same length, and what is right stands at the same place in each. Nothing is kept free beyond a right value that no result passes.
    """
    rights, beyond = [], []
    for c in range(len(columns)):
        found = [(one.value, one.error or 0.0) for group in groups for entry in group.entries if (one := entry.found[c]) is not None]
        found += [(guide, 0.0) for group in groups if (guide := group.guide_at(c)) is not None]
        low, high = min(group.right[c] for group in groups), max(group.right[c] for group in groups)
        rights.append((low, high))
        beyond.append((max(0.0, low - min(value - error for value, error in found)), max(0.0, max(value + error for value, error in found) - high)))
    limits = []
    for column, (low, high) in zip(columns, rights, strict=True):
        below, above = (max(ends[side] for ends, other in zip(beyond, columns, strict=True) if other.quantity == column.quantity) for side in (0, 1))
        room = BESIDE * (high - low + below + above)
        limits.append((low - below - (room if below else 0.0), high + above + (room if above else 0.0)))
    return limits


def _errors_lead(groups: Sequence[Group]) -> bool:
    """Whether every error bar is longer than the longest bar: the values are then dots, in all columns, since a bar of nearly no length marks no place."""
    results = [(found, right) for group in groups for entry in group.entries for found, right in zip(entry.found, group.right, strict=True) if found is not None]
    return min(found.error or 0.0 for found, _ in results) > max(abs(found.value - right) for found, right in results)


def _starts_at_zero(groups: Sequence[Group], limits: Sequence[tuple[float, float]]) -> bool:
    """Whether 0 is right everywhere and every bar starts there, at the panel's edge, as for an error: the axis says it, and a line along the edge would only puzzle."""
    return all(right == 0.0 == low for group in groups for right, (low, _) in zip(group.right, limits, strict=True))


def _panel(ax: Axes, groups: Sequence[Group], rows: Sequence[Sequence[float]], column: int, limits: tuple[float, float], look: Look, line: bool) -> None:
    """The results of one column, each a bar from what is right to its value (a dot where the errors lead) with its error, each group in its ``rows`` above an axis with numbers.

    ``line``: whether a dashed line marks what is right.
    """
    dots = _errors_lead(groups)
    for group, places in zip(groups, rows, strict=True):
        right = group.right[column]
        if line:  # not cut where one group's stands at the panel's edge
            ax.plot([right, right], [places[0] - 0.5, places[-1] + 0.5], color=look.grey, lw=look.exact_width, ls=DASHES, zorder=3, clip_on=False)
        if (guide := group.guide_at(column)) is not None:
            ax.plot([guide, guide], [places[0] - 0.5, places[-1] + 0.5], zorder=0, **_guide_look(look))
        for row, entry in zip(places, group.entries, strict=True):
            found = entry.found[column]
            if found is None:
                continue
            if not dots:
                ax.barh(row, found.value - right, left=right, height=THICK, color=entry.colour, alpha=look.result_shade, lw=0, zorder=1)
            if found.error is not None:
                _error(ax, [found.value], [row], [found.error], look, entry.colour if dots else None)
    ax.set(xlim=limits, ylim=(rows[-1][-1] + 0.5, -0.5), yticks=[])
    ax.spines[["top", "right", "left"]].set_visible(False)
    under_groups = [ax.secondary_xaxis(places[-1] + 0.5, transform=ax.transData) for places in rows[:-1]]  # the panel's own axis stands under the last one
    for under in under_groups:
        under.set_alignment("bottom")  # by itself it takes a place above 0.5 for the top of a panel, with the numbers over the line
    for axis in (ax, *under_groups):
        axis.tick_params(labelsize=look.text_size, colors=look.ink)


def _guide_look(look: Look) -> dict[str, Any]:
    """How a guide's line looks, in the panels and in the key."""
    return {"color": look.grey, "lw": look.arrow_width, "ls": DASHES}


def _error(ax: Axes, values: list[float], rows: list[float], errors: list[float], look: Look, dot: str | None, label: str = "") -> ErrorbarContainer:
    """Error bars in ink, around a dot of the colour ``dot`` if there is one."""
    mark: dict[str, Any] = {"fmt": "none"} if dot is None else {"fmt": "o", "ms": look.dot_size, "color": dot}
    return ax.errorbar(values, rows, xerr=errors, ecolor=look.ink, elinewidth=look.arrow_width, capsize=look.dot_size / 2, capthick=look.arrow_width, zorder=5, label=label, **mark)


@in_its_fonts
def draw(
    groups: Sequence[Group],
    columns: Sequence[Column],
    title: str,
    look: Look,
    right: str,
    error: str = "",
    key: Sequence[Words] = (),
    foot: Sequence[Words] = (),
    without: str = "not run",
    guide: str = "",
) -> Figure:
    """The groups under each other, a row for each entry, and a panel for each column with the numbers at its left.

    ``right``: what the dashed line is (there is none, and no word of it, where every bar starts from 0 at the panel's edge: say in ``foot`` what 0 means),
    ``error``: what the error bars are; ``key`` and ``foot``: lines of words above and below the rows,
    ``without``: what stands in place of a number where a method has no result, ``guide``: the method whose results are the guides of the groups.

    Raises:
        FigureError: a group without entries, one that has not one result and one right value for each column, a guide that would not be understood, or a foot too long to be read.
    """
    for group in groups:
        if not group.entries or {len(group.right), *(len(entry.found) for entry in group.entries)} != {len(columns)}:
            raise FigureError(f"{group.name!r}: give at least one entry, and one result and one right value for each of the {len(columns)} columns.")
        if group.guide and len(group.guide) != len(columns):
            raise FigureError(f"{group.name!r}: its guide has {len(group.guide)} values for {len(columns)} columns: give one for each, None where the method has none.")
    guided = any(group.guide_at(c) is not None for group in groups for c in range(len(columns)))
    if guided and not guide:
        raise FigureError(NO_NAME)
    refuse_long_foot(foot, look)
    results = [[entry.found[c] for group in groups for entry in group.entries] for c in range(len(columns))]
    if empty := [column.title or column.quantity for column, found in zip(columns, results, strict=True) if not any(found)]:
        raise FigureError(f"no method has a result in the columns {empty}: leave them out.")
    if any(found is not None and found.error is not None for of_column in results for found in of_column) and not error:
        raise FigureError("some results have an error bar: say in `error` what it is.")
    limits = _limits(groups, columns)
    line_at_right = not _starts_at_zero(groups, limits)
    if guided and line_at_right:
        raise FigureError(f"a dashed line already marks {right!r}, and the guide {guide!r} would be a second one: give that method a row of its own.")
    ruler, line, tall, gap = Ruler(look), LINE_HEIGHT * look.text_size / POINTS, ROW * look.text_size / POINTS, look.gap_in
    # a group is one row for its name and one for each entry; the names of the entries stand a little to the right of it
    starts = [0.0, *itertools.accumulate(len(group.entries) + 1 + APART for group in groups)]
    rows = [[start + 1 + i for i in range(len(group.entries))] for start, group in zip(starts, groups, strict=False)]
    entries = [entry for group in groups for entry in group.entries]
    names = gap + max(ruler.width(Words(entry.name, bold=entry.bold)) for entry in entries) + gap
    numbers = [max(ruler.width(Words(_said(entry.found[c], without), bold=entry.bold)) for entry in entries) for c in range(len(columns))]
    page = look.page_width_in
    wide = (page - names - sum(numbers) - 3 * gap * len(columns) + gap) / len(columns)
    if wide <= 0:
        raise FigureError("the names and numbers leave no room for the bars: shorten the longest name, or give fewer columns.")
    head = [[Words(title, bold=True, size=look.title_size)], *([words] for words in key)]
    titled = any(column.title for column in columns)
    top = gap / 2 + sum(ruler.line_height(words) for words in head) + 1.9 * line + (1.8 * line if titled else 0.0)
    down, axis = (starts[-1] - APART) * tall, 2.6 * line
    height = top + down + axis + sum(ruler.height(words) for words in foot) + gap
    fig = plt.figure(figsize=(page, height))
    below = put(fig, head, gap / 2, look)
    put(fig, [[words] for words in foot], top + down + axis + gap / 2, look)
    left = names
    for c, (column, room) in enumerate(zip(columns, numbers, strict=True)):
        left += room + gap  # the numbers stand between the names and the bars, so that a row is read in one go
        ax = fig.add_axes((left / page, 1 - (top + down) / height, wide / page, down / height), facecolor="none")
        _panel(ax, groups, rows, c, limits[c], look, line_at_right)
        ax.set_xlabel(column.quantity, fontsize=look.text_size, color=look.ink)
        if column.title:
            fig.text((left + wide / 2) / page, 1 - (top - 0.75 * line) / height, column.title, ha="center", va="center", fontsize=look.heading_size, weight="bold", color=look.ink)
        for row, entry in zip(itertools.chain(*rows), entries, strict=True):
            at = 1 - (top + (row + 0.5) * tall) / height
            weight = "bold" if entry.bold else "normal"
            absent = entry.found[c] is None
            shade, heavy = (look.grey, "normal") if absent else (entry.colour, weight)
            fig.text((left - gap) / page, at, _said(entry.found[c], without), ha="right", va="center", fontsize=look.text_size, weight=heavy, color=shade)
            if c == 0:
                fig.text(gap / page, at, entry.name, ha="left", va="center", fontsize=look.text_size, weight=weight, color=entry.colour)
        left += wide + 2 * gap
    for start, group in zip(starts, groups, strict=False):
        at = 1 - (top + (start + 0.6) * tall) / height
        fig.text(look.edge_in / page, at, group.name, ha="left", va="center", fontsize=look.heading_size, weight="bold", color=look.ink)
        if group.note:
            after = look.edge_in + ruler.width(Words(group.name, bold=True, size=look.heading_size)) + gap
            fig.text(after / page, at, group.note, ha="left", va="center", fontsize=look.text_size, color=look.grey)
    handles: list[Line2D | ErrorbarContainer] = [Line2D([], [], color=look.grey, lw=look.exact_width, ls=DASHES, label=right)] if line_at_right else []
    if guided:
        handles.append(Line2D([], [], label=guide, **_guide_look(look)))
    if error:
        handles.append(_error(fig.axes[0], [], [], [], look, look.grey if _errors_lead(groups) else None, error))
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - below / height), ncol=len(handles), frameon=False, fontsize=look.text_size, borderpad=0.2)
    return fig
