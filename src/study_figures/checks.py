"""What a figure must pass before it is written: nothing cut off, on top of each other, too small, too pale or run through by a line.

``text_faults`` reads every word a reader sees; ``check`` adds the rules of dartwork-mpl's checker. Neither says whether a figure is understood: a reader does.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import dartwork_mpl
from matplotlib.figure import Figure
from matplotlib.text import Text

from study_figures.look import Look, in_its_fonts

if TYPE_CHECKING:
    from study_figures.network import Words

SLACK_PX = 1.5  # pixels two boxes may share: their own padding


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


@in_its_fonts
def check(fig: Figure, look: Look) -> None:
    """Refuses a figure with a fault in its text, or with one that dartwork-mpl's checker names (but for ``look.not_refused``).

    Raises:
        FigureError: naming each fault.
    """
    fig.set_dpi(look.dpi)  # as it is written: a figure made outside the look's fonts has another one
    faults = text_faults(fig, look.smallest_text, look.page_width_in, look.edge_in)
    found = dartwork_mpl.check(fig)
    faults += [str(finding) for finding in found.items if finding.rule not in look.not_refused]
    faults += [f"could not be checked: {rule}" for rule in found.skipped]
    if faults:
        raise FigureError("the figure cannot be read; move, shorten or enlarge what is named:\n" + "\n".join(faults))
