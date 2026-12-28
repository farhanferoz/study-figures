"""What a figure must pass before it is written: nothing cut off, on top of each other, too small, too pale or run through by a line.

``text_faults`` reads every word a reader sees; ``check`` adds the rules of dartwork-mpl's checker. Neither says whether a figure is understood: a reader does.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import dartwork_mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgba
from matplotlib.figure import Figure, FigureBase, SubFigure
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from study_figures.look import Look, in_its_fonts

if TYPE_CHECKING:
    from study_figures.network import Words

POINTS = 72.0  # in an inch
SLACK_PX = 1.5  # pixels two boxes may share: their own padding
NOTHING_DRAWN = ("None", "none", " ", "", None)  # matplotlib's names for no line and for no marker


class FigureError(ValueError):
    """A figure that a reader could not read."""


def refuse_long_foot(foot: Sequence[Words], look: Look) -> None:
    """Refuses more lines of small print under a figure than anybody reads.

    Raises:
        FigureError: there are more than ``look.foot_lines``.
    """
    if (lines := sum(len(words.text.splitlines()) for words in foot)) > look.foot_lines:
        raise FigureError(
            f"{lines} lines of small print under a figure: at most {look.foot_lines} are read. Draw what a reader must see, and move the rest to the note beside the picture."
        )


def _subfigures(fig: FigureBase) -> list[SubFigure]:
    """Every subfigure, those inside others too."""
    return [part for own in fig.subfigs for part in (own, *_subfigures(own))]


def _texts(fig: Figure) -> list[Text]:
    """Every text a reader sees: the figure's own, the legends', and each panel's titles, labels, notes and the tick labels in view."""
    found = [*fig.texts, *[t for legend in fig.legends for t in (legend.get_title(), *legend.get_texts())]]
    for part in _subfigures(fig):
        found += [*part.texts, *[t for legend in part.legends for t in (legend.get_title(), *legend.get_texts())]]
    for ax in [*fig.axes, *[child for parent in fig.axes for child in parent.child_axes if child not in fig.axes]]:
        if not ax.get_visible():
            continue
        found += ax.texts  # a text in an axes whose axis is switched off (a caption) is still on the image
        found += [cell.get_text() for table in ax.tables for cell in table.get_celld().values()]
        if not ax.axison:
            continue
        found += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]  # type: ignore[attr-defined]
        legend = ax.get_legend()
        if legend is not None:
            found += [legend.get_title(), *legend.get_texts()]
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            found += [tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high]
    return [t for t in found if t.get_visible() and t.get_text().strip()]


def words_on(fig: Figure) -> str:
    """Every word a reader sees, one text after the other."""
    return " ".join(t.get_text() for t in _texts(fig))


def text_faults(fig: Figure, smallest: float = 0.0, page_width_in: float | None = None, edge_in: float = 0.0) -> list[str]:
    """Each text that overlaps another, leaves the image, or comes out under ``smallest`` points with the figure at ``page_width_in``.

    At the left and right edges a text's box keeps ``edge_in`` inches clear.
    """
    fig.canvas.draw()
    texts = _texts(fig)
    boxes = [(t.get_text().replace("\n", " "), t.get_window_extent()) for t in texts]
    edge, keep = fig.bbox, edge_in * fig.dpi
    faults = [
        f"cut off at the image's edge: {name!r}" for name, b in boxes if b.x0 < edge.x0 + keep or b.x1 > edge.x1 - keep or b.y0 < edge.y0 - SLACK_PX or b.y1 > edge.y1 + SLACK_PX
    ]
    for (one, a), (other, b) in itertools.combinations(boxes, 2):
        if min(a.x1, b.x1) - max(a.x0, b.x0) > SLACK_PX and min(a.y1, b.y1) - max(a.y0, b.y0) > SLACK_PX:
            faults.append(f"overlap: {one!r} and {other!r}")
    if page_width_in is not None:
        shrink = min(1.0, page_width_in / fig.get_figwidth())
        sizes = [(float(t.get_fontsize()) * shrink, t.get_text()) for t in texts]
        faults += sorted({f"{size:.1f} points on the page, under {smallest}: {text!r}" for size, text in sizes if size < smallest})
    return faults


def _with_scales(fig: Figure) -> list[Axes]:
    """The panels in which a line stands for values; without its axis a panel is a drawing, and its lines are links."""
    return [ax for ax in fig.axes if ax.get_visible() and ax.axison]


def gap_faults(fig: Figure, longest_in: float, times_usual: float) -> list[str]:
    """Each curve that runs straight over a gap in its values, with no dot at both ends of it: there it reads as measured, and nothing was.

    A gap: a step on the page of more than ``longest_in`` inches and more than ``times_usual`` times the curve's middle step. Values far apart everywhere are no gap.
    """
    fig.canvas.draw()
    faults = []
    for ax in _with_scales(fig):
        dotted = [line for line in ax.lines if line.get_visible() and line.get_marker() not in NOTHING_DRAWN and line.get_transform() == ax.transData]
        dots = [ax.transData.transform(line.get_xydata()) for line in dotted]
        for line in ax.lines:
            values = np.asarray(line.get_xydata(), dtype=float)
            if not line.get_visible() or line.get_linestyle() in NOTHING_DRAWN or line.get_marker() not in NOTHING_DRAWN or line.get_transform() != ax.transData:
                continue
            seen = np.clip(ax.transData.transform(values), ax.bbox.min, ax.bbox.max)  # what leaves the panel is not on the page
            steps = np.hypot(*np.diff(seen, axis=0).T) / fig.dpi
            if not np.isfinite(steps).any():
                continue
            usual = float(np.nanmedian(steps))
            if dots:
                marked = np.array([np.nanmin(np.hypot(*(np.concatenate(dots) - place).T)) < SLACK_PX for place in ax.transData.transform(values)])
                steps = np.where(marked[:-1] & marked[1:], 0.0, steps)
            at = int(np.nanargmax(steps))
            if steps[at] > max(longest_in, times_usual * usual):
                faults.append(
                    f"a line over a gap: panel {ax.get_title() or ax.get_title('left')!r} has no value between {values[at, 0]:g} and {values[at + 1, 0]:g}, "
                    f"but a straight line of {steps[at]:.1f} inches: add the missing values, start every panel's curve where all have values, or choose an axis that spreads them. "
                    "Whatever it is, do the same in every panel: dots or an opening in this one alone is read as a finding."
                )
    return faults


def band_faults(fig: Figure, touching: float) -> list[str]:
    """Each curve whose dots run into each other, so that it is a thick band and its small steps are lost.

    A curve: values in order along the panel, so a cloud of single rows is none. ``touching``: the share of neighbours that may lie closer than a dot is wide.
    """
    fig.canvas.draw()
    faults = []
    for ax in _with_scales(fig):
        for line in ax.lines:
            values = np.asarray(line.get_xydata(), dtype=float)
            if not line.get_visible() or line.get_marker() in NOTHING_DRAWN or line.get_transform() != ax.transData or not (np.diff(values[:, 0]) > 0).all():
                continue
            steps = np.hypot(*np.diff(ax.transData.transform(values), axis=0).T) / fig.dpi * POINTS
            if steps.size and float((steps < line.get_markersize()).mean()) > touching:
                faults.append(
                    f"dots run into a thick band: panel {ax.get_title() or ax.get_title('left')!r}, {len(values)} dots of {line.get_markersize():g} points: "
                    "draw a thin line, with dots only where values stand apart."
                )
    return faults


def uneven_faults(fig: Figure) -> list[str]:
    """Each colour that is a plain curve in one panel and has dots in another panel on the same axes: a reader looks for what the dots mean there.

    On the same axes: the two share an axis, or both axes have the same names. Three of ten panels had dots, where values had been left out; three
    readers asked why.
    """
    found: dict[str, tuple[dict[str, None], dict[str, None]]] = {}  # for each colour the panels where it is plain and where it has dots, each once
    for one, other in itertools.combinations(_with_scales(fig), 2):
        shared = any(axes.joined(one, other) for axes in (one.get_shared_x_axes(), one.get_shared_y_axes()))
        names = one.get_xlabel(), one.get_ylabel()
        if not shared and not (all(names) and names == (other.get_xlabel(), other.get_ylabel())):
            continue
        ways, others = _ways_drawn(one), _ways_drawn(other)
        for colour in ways.keys() & others.keys():
            if "line" in ways[colour] & others[colour] and ways[colour] != others[colour]:
                pair = (other, one) if "dots" in ways[colour] else (one, other)
                for panels, ax in zip(found.setdefault(colour, ({}, {})), pair, strict=True):
                    panels[_name(ax)] = None
    return [
        f"one curve drawn in two ways: {colour} is a plain line in panel {', '.join(plain)} and has dots in panel {', '.join(dotted)}: "
        "draw it the same way in every panel, or give the dots a colour of their own and name them."
        for colour, (plain, dotted) in found.items()
    ]


def _name(ax: Axes) -> str:
    """How a message names a panel."""
    return repr(ax.get_title() or ax.get_title("left"))


def _ways_drawn(ax: Axes) -> dict[str, set[str]]:
    """For each colour of the values in a panel, whether they are joined by a line, marked by dots, or both."""
    ways: dict[str, set[str]] = {}
    for line in ax.lines:
        if not line.get_visible() or line.get_transform() != ax.transData:
            continue
        if line.get_linestyle() not in NOTHING_DRAWN:
            ways.setdefault(to_hex(line.get_color()), set()).add("line")
        if line.get_marker() not in NOTHING_DRAWN:
            ways.setdefault(to_hex(line.get_markeredgecolor()), set()).add("dots")
    return ways


def cover_faults(fig: Figure) -> list[str]:
    """Each picture under a filled box of the figure itself, which is drawn over the panels unless it is put behind them."""
    faults = []
    for ax in fig.axes:
        frame = ax.get_window_extent()
        for box in fig.patches + [artist for artist in fig.artists if isinstance(artist, Patch)]:
            if not ax.images or not box.get_visible() or not box.get_fill() or to_rgba(box.get_facecolor())[3] == 0 or box.get_zorder() < ax.get_zorder():
                continue
            shared = Bbox.intersection(frame, box.get_window_extent())
            if shared is not None and shared.width * shared.height > frame.width * frame.height / 2:
                faults.append(f"a box covers the picture of the panel at {np.round(ax.get_position().bounds, 2).tolist()}: give the box a zorder below 0.")
    return faults


@in_its_fonts
def check(fig: Figure, look: Look) -> None:
    """Refuses a figure with a fault in its text, a line over a gap in its values, dots that run into a band, a curve drawn in two ways or a box over a picture.

    And one with a fault that dartwork-mpl's checker names (but for ``look.not_refused``).

    Raises:
        FigureError: naming each fault.
    """
    fig.set_dpi(look.dpi)  # as it is written: a figure made outside the look's fonts has another one
    faults = text_faults(fig, look.smallest_text, look.page_width_in, look.edge_in)
    faults += gap_faults(fig, look.longest_gap_in, look.gap_times_usual) + band_faults(fig, look.dots_touching) + uneven_faults(fig) + cover_faults(fig)
    found = dartwork_mpl.check(fig)
    faults += [str(finding) for finding in found.items if finding.rule not in look.not_refused]
    faults += [f"could not be checked: {rule}" for rule in found.skipped]
    if faults:
        raise FigureError("the figure cannot be read; move, shorten or enlarge what is named:\n" + "\n".join(faults))
