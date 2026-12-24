"""What a figure must pass before it is written: nothing cut off, on top of each other, too small, too pale or run through by a line.

``text_faults`` reads every word a reader sees; ``check`` adds the rules of dartwork-mpl's checker. Neither says whether a figure is understood: a reader does.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import dartwork_mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.text import Text

from study_figures.look import Look, in_its_fonts

if TYPE_CHECKING:
    from study_figures.network import Words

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


def _texts(fig: Figure) -> list[Text]:
    """Every text a reader sees: the figure's own, the legends', and each panel's titles, labels, notes and the tick labels in view."""
    found = [*fig.texts, *[t for legend in fig.legends for t in legend.get_texts()]]
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        found += ax.texts  # a text in an axes whose axis is switched off (a caption) is still on the image
        if not ax.axison:
            continue
        found += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]  # type: ignore[attr-defined]
        legend = ax.get_legend()
        if legend is not None:
            found += legend.get_texts()
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            found += [tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high]
    return [t for t in found if t.get_visible() and t.get_text().strip()]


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


def gap_faults(fig: Figure, longest_in: float, times_usual: float) -> list[str]:
    """Each curve that runs straight over a gap in its values, with no mark on them: there it reads as measured, and nothing was.

    A gap: a step on the page of more than ``longest_in`` inches and more than ``times_usual`` times the curve's middle step. Values far apart everywhere are no gap.
    """
    fig.canvas.draw()
    faults = []
    for ax in fig.axes:
        for line in ax.lines:
            values = np.asarray(line.get_xydata(), dtype=float)
            if not line.get_visible() or line.get_linestyle() in NOTHING_DRAWN or line.get_marker() not in NOTHING_DRAWN or line.get_transform() != ax.transData:
                continue
            steps = np.hypot(*np.diff(ax.transData.transform(values), axis=0).T) / fig.dpi
            if not np.isfinite(steps).any():
                continue
            at = int(np.nanargmax(steps))
            if steps[at] > max(longest_in, times_usual * float(np.nanmedian(steps))):
                faults.append(
                    f"a line over a gap: panel {ax.get_title() or ax.get_title('left')!r} has no value between {values[at, 0]:g} and {values[at + 1, 0]:g}, "
                    f"but a straight line of {steps[at]:.1f} inches: mark every value with a dot, leave the gap open, add the missing values, or choose an axis that spreads them."
                )
    return faults


@in_its_fonts
def check(fig: Figure, look: Look) -> None:
    """Refuses a figure with a fault in its text, with a line over a gap in its values, or with one that dartwork-mpl's checker names (but for ``look.not_refused``).

    Raises:
        FigureError: naming each fault.
    """
    fig.set_dpi(look.dpi)  # as it is written: a figure made outside the look's fonts has another one
    faults = text_faults(fig, look.smallest_text, look.page_width_in, look.edge_in)
    faults += gap_faults(fig, look.longest_gap_in, look.gap_times_usual)
    found = dartwork_mpl.check(fig)
    faults += [str(finding) for finding in found.items if finding.rule not in look.not_refused]
    faults += [f"could not be checked: {rule}" for rule in found.skipped]
    if faults:
        raise FigureError("the figure cannot be read; move, shorten or enlarge what is named:\n" + "\n".join(faults))
