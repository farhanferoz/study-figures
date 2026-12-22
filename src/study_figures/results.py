"""Results in rows: each a bar with its number and its error, in groups, and in every group the value that would be right.

A bar runs from the right value to the result, so its length is how far off the result is. The caller gives names and numbers, never a place.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from study_figures.checks import FigureError
from study_figures.curves import DASHES
from study_figures.look import Look, in_its_fonts
from study_figures.network import Words
from study_figures.words import LINE_HEIGHT, POINTS, Ruler, put

ROW = 1.75  # of the text size, the height of a row
APART = 0.5  # of a row, between two groups
THICK = 0.6  # of a row, a bar
BESIDE = 0.03  # of the range of the values, kept free beyond a result at the end


@dataclass(frozen=True)
class Found:
    """One result: its value, its number as the figure says it, and the half length of its error bar (a standard error, a standard deviation) if it has one."""

    value: float
    said: str
    error: float | None = None


@dataclass(frozen=True)
class Entry:
    """What one method gave, a result for each column. ``outline``: a variant of the method, in the same colour with an empty bar."""

    name: str
    found: tuple[Found, ...]
    colour: str
    bold: bool = False
    outline: bool = False


@dataclass(frozen=True)
class Group:
    """The rows of one case under its name; ``right``: the value that would be right in it, one for each column; ``note``: grey words after the name."""

    name: str
    entries: tuple[Entry, ...]
    right: tuple[float, ...]
    note: str = ""


@dataclass(frozen=True)
class Column:
    """One quantity on its own axis. Columns of the same quantity have axes of the same length, so that their bars can be compared."""

    quantity: str
    title: str = ""


def table(groups: Sequence[Group], columns: Sequence[Column]) -> pd.DataFrame:
    """Every plotted value, a line for each result."""
    return pd.DataFrame(
        {"group": group.name, "name": entry.name, "quantity": " ".join(filter(None, (column.title, column.quantity))), "value": found.value, "error": found.error, "right": right}
        for group in groups
        for entry in group.entries
        for column, found, right in zip(columns, entry.found, group.right, strict=True)
    )


def _limits(groups: Sequence[Group], column: int) -> tuple[float, float]:
    """The range of a column's axis: every result with its error and every right value; room beyond a result at the end and none beyond a right value."""
    rights = [group.right[column] for group in groups]
    ends = [entry.found[column].value + sign * (entry.found[column].error or 0.0) for group in groups for entry in group.entries for sign in (-1, 1)]
    low, high = min(*rights, *ends), max(*rights, *ends)
    room = BESIDE * (high - low)
    return low - (room if min(ends) <= min(rights) else 0.0), high + (room if max(ends) >= max(rights) else 0.0)


def _equal_lengths(columns: Sequence[Column], limits: Sequence[tuple[float, float]], groups: Sequence[Group]) -> list[tuple[float, float]]:
    """The ranges with those of one quantity equally long: a shorter one grows at its upper end, or at its lower end where only the upper one is a right value."""
    found = []
    for c, (low, high) in enumerate(limits):
        length = max(end - start for column, (start, end) in zip(columns, limits, strict=True) if column.quantity == columns[c].quantity)
        rights = [group.right[c] for group in groups]
        found.append((high - length, high) if high == max(rights) and low != min(rights) else (low, low + length))
    return found


def _panel(ax: Axes, groups: Sequence[Group], rows: Sequence[Sequence[float]], column: int, limits: tuple[float, float], look: Look) -> None:
    """The results of one column, each a bar from what is right to its value, each group in its ``rows``."""
    for group, places in zip(groups, rows, strict=True):
        right = group.right[column]
        for row, entry in zip(places, group.entries, strict=True):
            found = entry.found[column]
            _bar(ax, found.value, right, row, entry, look)
            if found.error is not None:
                _error(ax, [found.value], [row], [found.error], look)
        ax.plot([right, right], [places[0] - 0.5, places[-1] + 0.5], color=look.ink, lw=look.exact_width, ls=DASHES, zorder=3)
    ax.set(xlim=limits, ylim=(rows[-1][-1] + 0.5, -0.5), yticks=[])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=look.text_size, colors=look.ink)


def _bar(ax: Axes, value: float, right: float, row: float, entry: Entry, look: Look) -> None:
    """The bar from what is right to the value, filled or an outline, and at the value a line in the full colour: a short error does not hide it, as it would a dot."""
    outline: dict[str, Any] = {"facecolor": look.paper, "edgecolor": entry.colour, "lw": look.arrow_width}
    filled: dict[str, Any] = {"color": entry.colour, "alpha": look.result_shade, "lw": 0}
    ax.barh(row, value - right, left=right, height=THICK, zorder=1, **(outline if entry.outline else filled))
    ax.plot([value, value], [row - THICK / 2, row + THICK / 2], color=entry.colour, lw=look.result_end, solid_capstyle="butt", zorder=4)


def _error(ax: Axes, values: list[float], rows: list[float], errors: list[float], look: Look, label: str = "") -> ErrorbarContainer:
    """Error bars in ink, lower than the bars they lie on."""
    return ax.errorbar(
        values,
        rows,
        xerr=errors,
        fmt="none",
        ecolor=look.ink,
        elinewidth=look.arrow_width,
        capsize=look.text_size * ROW * THICK / 4,
        capthick=look.arrow_width,
        zorder=5,
        label=label,
    )


@in_its_fonts
def draw(groups: Sequence[Group], columns: Sequence[Column], title: str, look: Look, right: str, error: str = "", key: Sequence[Words] = (), foot: Sequence[Words] = ()) -> Figure:
    """The groups under each other, a row for each entry, and a panel for each column with the numbers at its left.

    ``right``: what the dashed line is, ``error``: what the error bars are; ``key`` and ``foot``: lines of words above and below the rows.

    Raises:
        FigureError: a group without entries, or one that has not one result and one right value for each column.
    """
    for group in groups:
        if not group.entries or {len(group.right), *(len(entry.found) for entry in group.entries)} != {len(columns)}:
            raise FigureError(f"{group.name!r}: give at least one entry, and one result and one right value for each of the {len(columns)} columns.")
    if any(entry.found[c].error is not None for group in groups for entry in group.entries for c in range(len(columns))) and not error:
        raise FigureError("some results have an error bar: say in `error` what it is.")
    ruler, line, tall, gap = Ruler(look), LINE_HEIGHT * look.text_size / POINTS, ROW * look.text_size / POINTS, look.gap_in
    # a group is one row for its name and one for each entry; the names of the entries stand a little to the right of it
    starts = [0.0, *itertools.accumulate(len(group.entries) + 1 + APART for group in groups)]
    rows = [[start + 1 + i for i in range(len(group.entries))] for start, group in zip(starts, groups, strict=False)]
    entries = [entry for group in groups for entry in group.entries]
    names = gap + max(ruler.width(Words(entry.name, bold=entry.bold)) for entry in entries) + gap
    numbers = [max(ruler.width(Words(entry.found[c].said, bold=entry.bold)) for entry in entries) for c in range(len(columns))]
    page = look.page_width_in
    wide = (page - names - sum(numbers) - 2 * gap * len(columns)) / len(columns)
    if wide <= 0:
        raise FigureError("the names and numbers leave no room for the bars: shorten the longest name, or give fewer columns.")
    head = [[Words(title, bold=True, size=look.title_size)], *([words] for words in key)]
    titled = any(column.title for column in columns)
    top = gap / 2 + sum(ruler.line_height(words) for words in head) + 1.9 * line + (1.5 * line if titled else 0.0)
    down, axis = (starts[-1] - APART) * tall, 2.6 * line
    height = top + down + axis + sum(ruler.height(words) for words in foot) + gap
    fig = plt.figure(figsize=(page, height))
    below = put(fig, head, gap / 2, look)
    put(fig, [[words] for words in foot], top + down + axis + gap / 2, look)
    left, limits = names, _equal_lengths(columns, [_limits(groups, c) for c in range(len(columns))], groups)
    for c, (column, room) in enumerate(zip(columns, numbers, strict=True)):
        left += room + gap  # the numbers stand between the names and the bars, so that a row is read in one go
        ax = fig.add_axes((left / page, 1 - (top + down) / height, wide / page, down / height), facecolor="none")
        _panel(ax, groups, rows, c, limits[c], look)
        ax.set_xlabel(column.quantity, fontsize=look.text_size, color=look.ink)
        if column.title:
            fig.text((left + wide / 2) / page, 1 - (top - 0.75 * line) / height, column.title, ha="center", va="center", fontsize=look.heading_size, weight="bold", color=look.ink)
        for row, entry in zip(itertools.chain(*rows), entries, strict=True):
            at = 1 - (top + (row + 0.5) * tall) / height
            weight = "bold" if entry.bold else "normal"
            fig.text((left - gap) / page, at, entry.found[c].said, ha="right", va="center", fontsize=look.text_size, weight=weight, color=entry.colour)
            if c == 0:
                fig.text(gap / page, at, entry.name, ha="left", va="center", fontsize=look.text_size, weight=weight, color=entry.colour)
        left += wide + gap
    for start, group in zip(starts, groups, strict=False):
        at = 1 - (top + (start + 0.6) * tall) / height
        fig.text(look.edge_in / page, at, group.name, ha="left", va="center", fontsize=look.heading_size, weight="bold", color=look.ink)
        if group.note:
            after = look.edge_in + ruler.width(Words(group.name, bold=True, size=look.heading_size)) + gap
            fig.text(after / page, at, group.note, ha="left", va="center", fontsize=look.text_size, color=look.grey)
    handles: list[Line2D | ErrorbarContainer] = [Line2D([], [], color=look.ink, lw=look.exact_width, ls=DASHES, label=right)]
    if error:
        handles.append(_error(fig.axes[0], [], [], [], look, error))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - below / height), ncol=len(handles), frameon=False, fontsize=look.text_size, borderpad=0.2)
    return fig
