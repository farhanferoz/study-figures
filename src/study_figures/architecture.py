"""Architectures of networks side by side: ``draw`` puts a description (``network``) on the page at the places worked out for it (``placing``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch

from study_figures.checks import FigureError
from study_figures.look import Look, in_its_fonts
from study_figures.network import Block, Kind, Link, Network, Shape, Words
from study_figures.placing import Placed, Rect, place
from study_figures.words import Ruler

SMALL = 0.2  # of half a node: a rounded corner, and each of the three dots that stand for the nodes left out
DOTS_APART = 0.7  # of half a node, between two of these dots


@dataclass
class _Pen:
    """Draws on one page in inches, y downwards."""

    ax: Axes
    ruler: Ruler

    def words(self, x: float, y: float, words: Words, ha: str = "center") -> None:
        look = self.ruler.look
        self.ax.text(x, y, words.text, fontsize=self.ruler.size(words), color=words.colour or look.ink, weight="bold" if words.bold else "normal", ha=ha, va="center", zorder=5)

    def lines(self, x: float, top: float, lines: Sequence[Words], ha: str = "center") -> float:
        """Lines under each other from ``top``; returns where they end."""
        for words in lines:
            high = self.ruler.height(words)
            self.words(x, top + high / 2, words, ha)
            top += high
        return top

    def rect(self, rect: Rect, face: str, edge: str, rounding: float, width: float, zorder: float) -> None:
        shape = f"round,pad=0,rounding_size={rounding}"
        self.ax.add_patch(
            FancyBboxPatch((rect.left, rect.top), rect.right - rect.left, rect.bottom - rect.top, boxstyle=shape, facecolor=face, edgecolor=edge, lw=width, zorder=zorder)
        )

    def network(self, placed: Placed) -> None:
        """One network at the places worked out for it."""
        look, network = self.ruler.look, placed.network
        for frame in network.frames:
            rect = placed.rects[frame.name]
            if network.grounded(frame):
                self.rect(rect, look.ground, "none", look.frame_in, 0, 0)
            else:
                low, high = rect.bottom, rect.bottom - look.frame_in
                self.ax.plot([rect.left, rect.left, rect.right, rect.right], [high, low, low, high], color=look.ink, lw=look.arrow_width, solid_joinstyle="round", zorder=4)
        for block in network.blocks:
            self.block(placed, block)
        for link in network.links:
            if link.kind is Kind.WEIGHTS:
                self.weights(placed, link)
            else:
                self.flow(placed, link)

    def block(self, placed: Placed, block: Block) -> None:
        look, x, y, rect = self.ruler.look, placed.x[block.name], placed.y[block.name], placed.rects[block.name]
        if block.shape is Shape.BOX:
            self.rect(rect, look.paper, look.ink, look.pad_in, look.edge_width, 2)
            self.lines(x, rect.top + look.pad_in, block.words)
            return
        half = placed.diameter(block.name) / 2
        spots = placed.spots(block.name)
        for at, cell in spots:
            edge = cell.colour or look.grey
            if block.shape is Shape.CIRCLE:
                self.ax.add_patch(Circle((at, y), half, facecolor=look.paper, edgecolor=edge, lw=look.edge_width if cell.text else look.edge_width / 2, zorder=3))
            else:
                self.rect(Rect(at - half, y - half, at + half, y + half), look.paper, edge, half * SMALL, look.edge_width, 3)
            if cell.text:
                self.words(at, y, Words(cell.text, cell.colour, bold=True))
        if placed.shortened(block):
            for shift in (-1, 0, 1):
                self.ax.add_patch(Circle((x + shift * half * DOTS_APART, y), half * SMALL, facecolor=look.grey, edgecolor="none", zorder=3))
        if block.words:
            if placed.network.leaves_weights(block.name):
                high = self.ruler.area(block.words)[1]
                self.lines(spots[-1][0] + half + 2 * look.pad_in, y - high / 2, block.words, "left")
            else:
                self.lines(x, y + half + look.pad_in, block.words)

    def weights(self, placed: Placed, link: Link) -> None:
        """A thin line from every node to every node, from rim to rim."""
        look = self.ruler.look
        ends = [(np.array([[x, placed.y[name]] for x, _ in placed.spots(name)]), placed.diameter(name) / 2) for name in (link.start, link.end)]
        (starts, radius), (stops, other) = ends
        for a in starts:
            for b in stops:
                step = (b - a) / np.linalg.norm(b - a)
                self.ax.plot(
                    *np.array([a + radius * step, b - other * step]).T,
                    color=look.ink if link.strong else look.line,
                    lw=look.strong_weight_width if link.strong else look.weight_width,
                    zorder=1,
                )

    def flow(self, placed: Placed, link: Link) -> None:
        look = self.ruler.look
        wide = look.strong_arrow_width if link.strong else look.arrow_width
        style = {"arrowstyle": "-|>", "color": look.ink, "lw": wide, "shrinkA": 0, "shrinkB": 0, "mutation_scale": look.arrow_head}
        paths = placed.paths(link)
        for corners in paths:
            self.ax.plot(*corners[:-1].T, color=look.ink, lw=wide, solid_joinstyle="round", zorder=4)
            self.ax.annotate("", xy=corners[-1], xytext=corners[-2], arrowprops=style, zorder=4)
        if link.words:
            self.beside(placed, paths, Words(link.words, look.grey))

    def beside(self, placed: Placed, paths: list[np.ndarray], words: Words) -> None:
        """Words between two rows: to the left of the first arrow where the network has room there, else to the right of the last."""
        (left, y), (right, _) = paths[0][-2:].mean(axis=0), paths[-1][-2:].mean(axis=0)
        gap = 2 * self.ruler.look.pad_in
        if left - gap - self.ruler.width(words) >= placed.extent.left:
            self.words(left - gap, y, words, "right")
        else:
            self.words(right + gap, y, words, "left")


def _line_height(line: Sequence[Words], ruler: Ruler) -> float:
    """The room of words beside each other."""
    return max((ruler.height(words) for words in line), default=0.0)


@in_its_fonts
def draw(networks: Sequence[Network], title: str, look: Look, key: Sequence[Sequence[Words]] = (), foot: Sequence[Words] = ()) -> Figure:
    """The networks side by side under a title; ``key`` holds lines of words that say what colours and shapes mean, ``foot`` lines under everything.

    Raises:
        FigureError: a network cannot be drawn cleanly (``place``), or they are wider than the page together.
    """
    placed = place(networks, look)
    ruler = Ruler(look)
    spans = [p.extent for p in placed]
    widths = [max(s.right - s.left, ruler.area([Words(p.network.title, bold=True, size=look.heading_size), *p.network.footer])[0]) for s, p in zip(spans, placed, strict=True)]
    free = look.page_width_in - 2 * look.edge_in - sum(widths) - look.gap_in * (len(placed) - 1)
    if free < 0:
        named = ", ".join(f"{p.network.title!r} {w:.1f}" for p, w in zip(placed, widths, strict=True))
        raise FigureError(f"the networks are {-free:.1f} inches wider than the page together ({named}): shorten the words of the widest row, or draw fewer.")
    heading, headline = Words("", bold=True, size=look.heading_size), Words(title, bold=True, size=look.title_size)
    top = look.gap_in + ruler.height(headline) + sum(_line_height(line, ruler) for line in key) + look.gap_in
    first = top + ruler.height(heading) + look.gap_in
    bottom = first + max(s.bottom for s in spans)
    under = bottom + look.gap_in + max(ruler.area(p.network.footer)[1] for p in placed) + (look.gap_in if foot else 0)
    height = under + ruler.area(foot)[1] + look.gap_in
    fig = plt.figure(figsize=(look.page_width_in, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, look.page_width_in), ylim=(height, 0))
    ax.axis("off")
    pen = _Pen(ax, Ruler(look, fig))
    pen.words(look.page_width_in / 2, look.gap_in + ruler.height(headline) / 2, headline)
    line_top = look.gap_in + ruler.height(headline)
    for line in key:
        wide = [pen.ruler.width(w) for w in line]
        x = (look.page_width_in - sum(wide) - look.gap_in * (len(line) - 1)) / 2
        for words, width in zip(line, wide, strict=True):
            pen.words(x, line_top + _line_height(line, pen.ruler) / 2, words, "left")
            x += width + look.gap_in
        line_top += _line_height(line, pen.ruler)
    left = look.edge_in + free / (2 * len(placed))
    for one, span, width in zip(placed, spans, widths, strict=True):
        middle = left + width / 2
        shift = middle - span.centre
        pen.words(middle, top + ruler.height(heading) / 2, replace(heading, text=one.network.title))
        moved = replace(one, x={n: x + shift for n, x in one.x.items()}, y={n: y + first for n, y in one.y.items()}, floors={n: y + first for n, y in one.floors.items()})
        pen.network(moved)
        pen.lines(middle, bottom + look.gap_in, one.network.footer)
        left += width + look.gap_in + free / len(placed)
    pen.lines(look.page_width_in / 2, under, foot)
    return fig
