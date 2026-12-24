"""Architectures of networks side by side: ``draw`` puts a description (``network``) on the page at the places worked out for it (``placing``).

Under a network with a ``training`` stands the table of who trains what. ``refuse_twins`` refuses two networks that are drawn the same.
"""

from __future__ import annotations

import itertools
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch

from study_figures.checks import FigureError, refuse_long_foot
from study_figures.look import Look, in_its_fonts
from study_figures.network import Block, Kind, Link, Network, Shape, Words
from study_figures.placing import Placed, Rect, place, rows_of
from study_figures.words import POINTS, Ruler, put

SMALL = 0.2  # of half a node: a rounded corner, and each of the three dots that stand for the nodes left out
DOTS_APART = 0.7  # of half a node, between two of these dots
STRIP_HEADS = ("Part", "learns from", "step")  # the columns of the table under a network; the last only where training has steps


@dataclass
class _Pen:
    """Draws on one page in inches, y downwards."""

    ax: Axes
    ruler: Ruler

    def words(self, x: float, y: float, words: Words, ha: str = "center", ground: str | None = None) -> None:
        """One piece of words; with a ``ground`` it has a box of its own, which covers what runs under it."""
        look = self.ruler.look
        margin = look.pad_in / 2 * POINTS / self.ruler.size(words)  # a box's margin is counted in font sizes
        box = {} if ground is None else {"bbox": {"boxstyle": f"square,pad={margin}", "facecolor": ground, "edgecolor": "none"}}
        colour, weight = words.colour or look.ink, "bold" if words.bold else "normal"
        self.ax.text(x, y, words.text, fontsize=self.ruler.size(words), color=colour, weight=weight, ha=ha, va="center", zorder=5, **box)

    def lines(self, x: float, top: float, lines: Sequence[Words], ha: str = "center", ground: str | None = None) -> float:
        """Lines under each other from ``top``; returns where they end."""
        for words in lines:
            high = self.ruler.height(words)
            self.words(x, top + high / 2, words, ha, ground)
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

    def table(self, middle: float, top: float, rows: Sequence[Sequence[Words]]) -> None:
        """The table of who trains what, centred on ``middle``: its first row heads the columns, a thin rule under it."""
        look = self.ruler.look
        widths = _columns(rows, self.ruler)
        left = middle - _wide(widths, look) / 2
        for number, row in enumerate(rows):
            high, x = self.ruler.line_height(row), left
            for words, width in zip(row, widths, strict=True):
                self.words(x, top + high / 2, words, "left")
                x += width + look.strip_columns_in
            top += high
            if number == 0:
                self.ax.plot([left, left + _wide(widths, look)], [top, top], color=look.line, lw=look.weight_width, zorder=1)

    def block(self, placed: Placed, block: Block) -> None:
        look, x, y, rect = self.ruler.look, placed.x[block.name], placed.y[block.name], placed.rects[block.name]
        if block.new:
            self.rect(rect.grown(look.pad_in / 2), look.highlight, "none", look.pad_in, 0, 0.5)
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
                place = placed.beside(block.name)
                self.lines(place.left, place.top, block.words, "left")
            else:
                self.lines(x, y + half + look.pad_in, block.words)

    def stroke(self, link: Link, own: str, width: float) -> tuple[str, float, str | tuple[int, tuple[float, ...]]]:
        """Colour, width and dashes of a link's line, given what it has without a colour of its own."""
        look = self.ruler.look
        if not link.used:
            return look.unused, max(width, look.coloured_width), (0, look.unused_dash)
        if link.colour:
            return link.colour, width if link.strong else max(width, look.coloured_width), "solid"
        return own, width, "solid"

    def weights(self, placed: Placed, link: Link) -> None:
        """A line from every node to every node, from rim to rim, with its words on it."""
        look = self.ruler.look
        colour, width, dashes = self.stroke(link, look.ink if link.strong else look.line, look.strong_weight_width if link.strong else look.weight_width)
        for ends in placed.segments(link):
            self.ax.plot(*np.array(ends).T, color=colour, lw=width, ls=dashes, zorder=1)
        if link.words and placed.labels:
            rect, ground = placed.labels[link], look.highlight if link.new else look.paper
            if look.pieces_stacked:
                self.lines(rect.centre, rect.top, link.pieces(), ground=ground)
                return
            left = rect.left + look.pad_in / 2
            for words in link.pieces():
                self.words(left, (rect.top + rect.bottom) / 2, words, "left", ground)
                left += self.ruler.width(words) + look.piece_gap_in

    def flow(self, placed: Placed, link: Link) -> None:
        look = self.ruler.look
        colour, wide, dashes = self.stroke(link, look.ink, look.strong_arrow_width if link.strong else look.arrow_width)
        style = {"arrowstyle": "-|>", "color": colour, "lw": wide, "ls": dashes, "shrinkA": 0, "shrinkB": 0, "mutation_scale": look.arrow_head}
        paths = placed.paths(link)
        for corners in paths:
            self.ax.plot(*corners[:-1].T, color=colour, lw=wide, ls=dashes, solid_joinstyle="round", zorder=4)
            self.ax.annotate("", xy=corners[-1], xytext=corners[-2], arrowprops=style, zorder=4)
        if link.words:
            self.beside_arrows(placed, paths, link)

    def beside_arrows(self, placed: Placed, paths: list[np.ndarray], link: Link) -> None:
        """Words between two rows: to the left of the first arrow where the network has room there, else to the right of the last."""
        look, pieces = self.ruler.look, link.pieces(self.ruler.look.grey)
        (left, y), (right, _) = paths[0][-2:].mean(axis=0), paths[-1][-2:].mean(axis=0)
        gap = 2 * look.pad_in
        wide = sum(self.ruler.width(w) for w in pieces) + look.piece_gap_in * (len(pieces) - 1)
        leftwards = left - gap - wide >= placed.extent.left
        x = left - gap if leftwards else right + gap
        if link.new:
            start, high = x - wide if leftwards else x, self.ruler.line_height(pieces)
            self.rect(Rect(start, y - high / 2, start + wide, y + high / 2).grown(look.pad_in / 2), look.highlight, "none", look.pad_in, 0, 2)
        for words in reversed(pieces) if leftwards else pieces:
            self.words(x, y, words, "right" if leftwards else "left")
            x += (self.ruler.width(words) + look.piece_gap_in) * (-1 if leftwards else 1)


def _rows(network: Network, stepped: bool, look: Look) -> list[tuple[Words, ...]]:
    """The head and lines of the table under a network; none if it has no training."""
    if not network.training:
        return []
    columns = len(STRIP_HEADS) if stepped else len(STRIP_HEADS) - 1
    lines = [(one.part, one.rows, Words(str(one.step))) for one in network.training]
    return [tuple(Words(head, look.grey) for head in STRIP_HEADS[:columns]), *(line[:columns] for line in lines)]


def _columns(rows: Sequence[Sequence[Words]], ruler: Ruler) -> list[float]:
    """The width of each column."""
    return [max(ruler.width(words) for words in column) for column in zip(*rows, strict=True)]


def _wide(widths: Sequence[float], look: Look) -> float:
    """The width of a table with these columns."""
    return sum(widths) + look.strip_columns_in * max(len(widths) - 1, 0)


def _drawing(network: Network, look: Look) -> Hashable:
    """What a network's picture shows, without its colours, emphasis of ground, title, footer and the names of its blocks."""
    rows = rows_of([network])
    blocks = sorted(network.blocks, key=lambda b: rows[b.name])  # stable: within a row they stand in the order given
    at = {b.name: i for i, b in enumerate(blocks)}

    def said(words: Sequence[Words]) -> tuple[tuple[str, bool, float | None], ...]:
        return tuple((w.text, w.bold, w.size) for w in words)

    def end(name: str) -> tuple[bool, tuple[int, ...]]:
        return name not in at, tuple(sorted(at[m] for m in network.members(name)))

    return (
        tuple((rows[b.name], b.shape, tuple(c.text for c in b.cells), min(b.count or 0, look.nodes_drawn), (b.count or 0) > look.nodes_drawn, said(b.words)) for b in blocks),
        tuple(sorted((end(k.start), end(k.end), k.kind, " ".join(w.text for w in k.pieces()), k.used, k.strong) for k in network.links)),
        tuple(sorted(end(f.name)[1] for f in network.frames)),
        tuple((t.part.text, t.rows.text, t.step) for t in network.training),
    )


def refuse_twins(networks: Sequence[Network], look: Look | None = None) -> None:
    """Refuses two networks whose pictures differ only in colours, title, names of blocks or footer: a reader sees the same drawing twice.

    Raises:
        FigureError: naming the two by title.
    """
    look = look or Look.load()
    drawings = [(network.title, _drawing(network, look)) for network in networks]
    twins = [f"{one!r} and {other!r}" for (one, a), (other, b) in itertools.combinations(drawings, 2) if a == b]
    if twins:
        raise FigureError(f"drawn the same but for colours, title or footer: {'; '.join(twins)}. Draw what differs: a number, a line, a step, or leave one out.")


@in_its_fonts
def draw(networks: Sequence[Network], title: str, look: Look, key: Sequence[Sequence[Words]] = (), foot: Sequence[Words] = ()) -> Figure:
    """The networks side by side under a title; ``key`` holds lines of words that say what colours and shapes mean, ``foot`` lines under everything.

    Raises:
        FigureError: a network cannot be drawn cleanly (``place``), two are drawn the same (``refuse_twins``),
            they are wider than the page together, or the foot is too long to be read.
    """
    refuse_long_foot(foot, look)
    placed = place(networks, look)
    ruler = Ruler(look)
    spans = [p.extent for p in placed]
    stepped = any(len({t.step for t in n.training}) > 1 for n in networks)
    tables = [_rows(n, stepped, look) for n in networks]
    widths = [
        max(s.right - s.left, ruler.area([Words(p.network.title, bold=True, size=look.heading_size), *p.network.footer])[0], _wide(_columns(t, ruler), look))
        for s, p, t in zip(spans, placed, tables, strict=True)
    ]
    free = look.page_width_in - 2 * look.edge_in - sum(widths) - look.gap_in * (len(placed) - 1)
    if free < 0:
        named = ", ".join(f"{p.network.title!r} {w:.1f}" for p, w in zip(placed, widths, strict=True))
        raise FigureError(f"the networks are {-free:.1f} inches wider than the page together ({named}): shorten the words of the widest row, or draw fewer.")
    refuse_twins(networks, look)
    heading, headline = Words("", bold=True, size=look.heading_size), Words(title, bold=True, size=look.title_size)
    top = look.gap_in + ruler.height(headline) + sum(ruler.line_height(line) for line in key) + look.gap_in
    first = top + ruler.height(heading) + look.gap_in
    bottom = first + max(s.bottom for s in spans)
    stripped = bottom + look.gap_in + max(ruler.area(p.network.footer)[1] for p in placed)
    strip_high = max(sum(ruler.line_height(row) for row in t) for t in tables)  # the same under all networks
    under = stripped + (look.strip_in + strip_high if strip_high else 0) + (look.gap_in if foot else 0)
    height = under + ruler.area(foot)[1] + look.gap_in
    fig = plt.figure(figsize=(look.page_width_in, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, look.page_width_in), ylim=(height, 0))
    ax.axis("off")
    pen = _Pen(ax, Ruler(look, fig))
    pen.words(look.page_width_in / 2, look.gap_in + ruler.height(headline) / 2, headline)
    put(fig, key, look.gap_in + ruler.height(headline), look)
    left = look.edge_in + free / (2 * len(placed))
    for one, span, width, table in zip(placed, spans, widths, tables, strict=True):
        middle = left + width / 2
        shift = middle - span.centre
        pen.words(middle, top + ruler.height(heading) / 2, replace(heading, text=one.network.title))
        moved = replace(one, x={n: x + shift for n, x in one.x.items()}, y={n: y + first for n, y in one.y.items()}, floors={n: y + first for n, y in one.floors.items()})
        pen.network(moved)
        pen.lines(middle, bottom + look.gap_in, one.network.footer)
        if table:
            pen.table(middle, stripped + look.strip_in, table)
        left += width + look.gap_in + free / len(placed)
    pen.lines(look.page_width_in / 2, under, foot)
    return fig
