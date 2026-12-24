"""Works out where everything of an architecture stands, from its description alone.

``rows_of``: what comes from what decides the row, and the same name is the same row in every network. ``across``: the links as short as possible, nothing closer than a gap.
``place``: each row as high as its highest block; words on a weight line stand on it where they meet nothing.
What cannot be drawn cleanly is refused, with what is in the way named.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from graphlib import CycleError, TopologicalSorter

import numpy as np
from scipy.optimize import lsq_linear

from study_figures.checks import FigureError
from study_figures.look import Look, in_its_fonts
from study_figures.network import Block, Cell, Kind, Link, Network, Shape, Words
from study_figures.words import Ruler

ANCHOR = 1e-3  # weight that keeps a network from drifting sideways: its links alone fix only the distances


@dataclass(frozen=True)
class Rect:
    """A rectangle in inches, y downwards from the top of the page."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def centre(self) -> float:
        """Its middle, sideways."""
        return (self.left + self.right) / 2

    def grown(self, by: float) -> Rect:
        """The rectangle with a margin around it."""
        return Rect(self.left - by, self.top - by, self.right + by, self.bottom + by)

    def meets(self, other: Rect) -> bool:
        """Whether the two share any area."""
        return min(self.right, other.right) > max(self.left, other.left) and min(self.bottom, other.bottom) > max(self.top, other.top)

    @staticmethod
    def around(rects: Iterable[Rect]) -> Rect:
        """The smallest rectangle that holds all."""
        found = list(rects)
        return Rect(min(r.left for r in found), min(r.top for r in found), max(r.right for r in found), max(r.bottom for r in found))


def rows_of(networks: Sequence[Network]) -> dict[str, int]:
    """The row of every block name: below the last block it comes from; a block nothing leads to stands just above the first that uses it.

    Raises:
        FigureError: the links run in a circle.
    """
    parents: dict[str, set[str]] = {b.name: set() for n in networks for b in n.blocks}
    for network in networks:
        for link in network.links:
            for end in network.members(link.end):
                parents[end] |= set(network.members(link.start))
    try:
        order = list(TopologicalSorter(parents).static_order())
    except CycleError as circle:
        raise FigureError(f"no row fits {circle.args[1]}: one network has them in the opposite order of the other, or a link runs back; give them different names.") from circle
    row: dict[str, int] = {}
    for name in order:
        row[name] = 1 + max((row[p] for p in parents[name]), default=-1)
    return row | {name: min(row[c] for c in order if name in parents[c]) - 1 for name in order if not parents[name]}


@dataclass(frozen=True)
class Size:
    """How far a block reaches from the middle of its cells, in inches."""

    left: float
    right: float
    up: float
    down: float


def _passes(network: Network, link: Link, rows: dict[str, int]) -> dict[str, int]:
    """A name and a row for each place where a link that goes round passes a row between its ends."""
    above, below = max(rows[m] for m in network.members(link.start)), min(rows[m] for m in network.members(link.end))
    return {f"{link.start} to {link.end}, row {r}": r for r in range(above + 1, below)}


def across(network: Network, rows: dict[str, int], sizes: dict[str, Size], look: Look, round_: Sequence[Link] = ()) -> dict[str, float]:
    """The sideways place of each block: the sum of the squared sideways lengths of the links is least, with ``look.gap_in`` between neighbours.

    A frame's place is the middle of its fullest row; a block without links of its own is drawn to the middle of its innermost frame.
    Each link of ``round_`` gets a place without width in every row it passes, to the right of the blocks, the longest link outermost.
    """
    passes = [_passes(network, link, rows) for link in sorted(round_, key=lambda k: len(_passes(network, k, rows)))]
    rows = rows | {name: r for places in passes for name, r in places.items()}
    sizes = sizes | {name: Size(0, 0, 0, 0) for places in passes for name in places}
    names = sorted([b.name for b in network.blocks] + [name for places in passes for name in places], key=rows.__getitem__)  # sorted keeps the order within a row
    at, count = {name: i for i, name in enumerate(names)}, len(names)
    frames = sorted(network.frames, key=lambda f: len(f.members))
    # place = steps @ (first place of a row, then the room beyond the least gap to the neighbour) + least
    steps, least, low = np.zeros((count, count)), np.zeros(count), np.full(count, -np.inf)
    for i, name in enumerate(names):
        steps[i, i] = 1.0
        if i and rows[names[i - 1]] == rows[name]:
            before = names[i - 1]
            edges = sum((before in f.members) != (name in f.members) for f in frames)
            steps[i] += steps[i - 1]
            least[i] = least[i - 1] + sizes[before].right + look.gap_in + edges * look.frame_in + sizes[name].left
            low[i] = 0.0

    def middle(name: str) -> np.ndarray:
        """The weights with which the places of the blocks make up the place of a block or frame."""
        members = network.members(name)
        fullest = max((rows[m] for m in members), key=lambda r: sum(rows[m] == r for m in members))
        chosen = [at[m] for m in members if rows[m] == fullest]
        return np.isin(np.arange(count), chosen) / len(chosen)

    ends = {end for link in network.links for end in (link.start, link.end)}
    pulls = [middle(link.start) - middle(link.end) for link in network.links]
    pulls += [middle(b.name) - middle(next(f.name for f in frames if b.name in f.members)) for b in network.blocks if b.name not in ends]
    pulls += [middle(a) - middle(b) for places in passes for a, b in itertools.pairwise(places)]
    wanted = np.vstack([*pulls, ANCHOR * np.eye(count)])
    found = lsq_linear(wanted @ steps, -wanted @ least, bounds=(low, np.inf))
    if not found.success:
        raise FigureError(f"no places were found for {network.title!r} ({found.message}): describe it with fewer links that cross.")
    return dict(zip(names, (steps @ found.x + least).tolist(), strict=True))


@dataclass(frozen=True)
class Placed:
    """One network with every place worked out; sideways from its own middle line, down from the top of the first row."""

    network: Network
    rows: dict[str, int]
    sizes: dict[str, Size]
    x: dict[str, float]
    y: dict[str, float]
    cell: float  # width of a circle or square with a number
    look: Look
    round_: tuple[Link, ...] = ()  # the links that go round what stands between their ends
    floors: dict[str, float] = field(default_factory=dict)  # how low a frame reaches, where it stands in several networks

    def spots(self, name: str) -> list[tuple[float, Cell]]:
        """The sideways place of each cell of a block; of a layer with more nodes than are drawn, the middle one is left out."""
        block, wide = self.network.block(name), self.diameter(name)
        cells, step = block.cells or (Cell(),) * _nodes(block, self.look), wide + self.look.pad_in
        spots = [(self.x[name] + step * (i - (len(cells) - 1) / 2), cell) for i, cell in enumerate(cells)]
        return [spot for i, spot in enumerate(spots) if not (self.shortened(block) and i == len(spots) // 2)]

    def segments(self, link: Link) -> list[tuple[np.ndarray, np.ndarray]]:
        """The lines of a link with weights: from every node to every node, from rim to rim."""
        ends = [(np.array([[x, self.y[name]] for x, _ in self.spots(name)]), self.diameter(name) / 2) for name in (link.start, link.end)]
        (starts, radius), (stops, other) = ends
        found = []
        for a, b in itertools.product(starts, stops):
            step = (b - a) / np.linalg.norm(b - a)
            found.append((a + radius * step, b - other * step))
        return found

    def beside(self, name: str) -> Rect:
        """Where the words of a block that weights leave stand: to the right of its last node."""
        wide, high = Ruler(self.look).area(self.network.block(name).words)
        left = self.spots(name)[-1][0] + self.diameter(name) / 2 + 2 * self.look.pad_in
        return Rect(left, self.y[name] - high / 2, left + wide, self.y[name] + high / 2)

    @property
    def labelled(self) -> list[Link]:
        """The links with weights that carry words."""
        return [link for link in self.network.links if link.kind is Kind.WEIGHTS and link.words]

    @cached_property
    def labels(self) -> dict[Link, Rect] | None:
        """Where the words of each labelled line stand: on it, at the first place of ``look.label_places`` that leaves all others a place too; None: there is none.

        A label meets no other line, no block and no other label.
        """
        if not self.labelled:
            return {}
        others = {link: [path for k in self.network.links if k != link for path in self._traced(k)] for link in self.labelled}
        taken = [self.rects[b.name].grown(self.look.pad_in) for b in self.network.blocks]
        places = {link: [r for r in self._along_line(link) if not any(map(r.meets, taken)) and not any(_crosses(p, r) for p in others[link])] for link in self.labelled}
        chosen = _apart(list(places.values()), self.look.pad_in)
        return None if chosen is None else dict(zip(places, chosen, strict=True))

    def _traced(self, link: Link) -> list[np.ndarray]:
        """The corners of every line or arrow of a link."""
        return [np.array(ends) for ends in self.segments(link)] if link.kind is Kind.WEIGHTS else self.paths(link)

    def _along_line(self, link: Link) -> list[Rect]:
        """The places the words of a line can take, the best first: centred on it."""
        ruler, pieces = Ruler(self.look), link.pieces()
        widths = [ruler.width(w) for w in pieces]
        if self.look.pieces_stacked:
            wide, high = max(widths) + self.look.pad_in, sum(ruler.height(w) for w in pieces)
        else:
            wide = sum(widths) + self.look.piece_gap_in * (len(pieces) - 1) + self.look.pad_in
            high = ruler.line_height(pieces)
        a, b = self.segments(link)[0]
        centres = [a + share * (b - a) for share in self.look.label_places]
        return [Rect(float(x) - wide / 2, float(y) - high / 2, float(x) + wide / 2, float(y) + high / 2) for x, y in centres]

    def shortened(self, block: Block) -> bool:
        """Whether a layer has more nodes than are drawn."""
        return (block.count or 0) > self.look.nodes_drawn

    def diameter(self, name: str) -> float:
        """The width of one cell of a block."""
        return self.cell if self.network.block(name).cells else self.look.node_in

    @cached_property
    def rects(self) -> dict[str, Rect]:
        """Every block with its words, and every frame with what it holds."""
        found = {n: Rect(self.x[n] - s.left, self.y[n] - s.up, self.x[n] + s.right, self.y[n] + s.down) for n, s in self.sizes.items()}
        for frame in sorted(self.network.frames, key=lambda f: len(f.members)):
            inner = [f.name for f in self.network.frames if set(f.members) < set(frame.members)]
            rect = Rect.around(found[n] for n in (*frame.members, *inner)).grown(self.look.frame_in)
            found[frame.name] = replace(rect, bottom=max(rect.bottom, self.floors.get(frame.name, rect.bottom)))
        return found

    def paths(self, link: Link) -> list[np.ndarray]:
        """The corners of the arrows of a link: one from each number to the number under it where both ends hold equally many, else one.

        One arrow runs straight down where the narrower end's middle stands over or under the other, else from middle to middle, or round what is between.
        """
        start, end = self.rects[link.start], self.rects[link.end]
        if link in self.round_:
            passed = _passes(self.network, link, self.rows)
            corners = [(self.x[name], side) for name, r in passed.items() for side in self.span(r)]
            return [np.array([(start.centre, start.bottom), *corners, (end.centre, end.top)])]
        cells = [[] if name in {f.name for f in self.network.frames} else self.spots(name) for name in (link.start, link.end)]
        if len(cells[0]) == len(cells[1]) > 1:
            return [np.array([(a, start.bottom), (b, end.top)]) for (a, _), (b, _) in zip(*cells, strict=True)]
        narrow, wide = sorted((start, end), key=lambda r: r.right - r.left)
        if wide.left < narrow.centre < wide.right:
            return [np.array([(narrow.centre, start.bottom), (narrow.centre, end.top)])]
        return [np.array([(start.centre, start.bottom), (end.centre, end.top)])]

    def span(self, row: int) -> tuple[float, float]:
        """Top and bottom of a row, with the frames that begin or end at it."""
        tops = [self.rects[b.name].top for b in self.network.blocks if self.rows[b.name] == row]
        bottoms = [self.rects[b.name].bottom for b in self.network.blocks if self.rows[b.name] == row]
        for frame in self.network.frames:
            held = [self.rows[m] for m in frame.members]
            tops += [self.rects[frame.name].top] if min(held) == row else []
            bottoms += [self.rects[frame.name].bottom] if max(held) == row else []
        return min(tops), max(bottoms)

    @property
    def extent(self) -> Rect:
        """What the network takes on the page: its blocks, frames, the arrows that go round and the words on its lines."""
        corners = [path for link in self.round_ for path in self.paths(link)]
        return Rect.around([*self.rects.values(), *(self.labels or {}).values(), *(Rect(*c.min(axis=0), *c.max(axis=0)) for c in corners)])

    def blocked(self, link: Link) -> list[str]:
        """What an arrow runs through that is not its own."""
        blocks = {*self.network.members(link.start), *self.network.members(link.end)}
        own = blocks | {f.name for f in self.network.frames if blocks & set(f.members)}
        return [name for name, rect in self.rects.items() if name not in own and any(_crosses(path, rect) for path in self.paths(link))]

    def touch(self, one: Link, other: Link) -> bool:
        """Whether two arrows come too close: two that share a block may meet there, but not at their other ends."""
        pairs = list(itertools.product(self.paths(one), self.paths(other)))
        for shared, apart in ((0, -1), (-1, 0)):
            if (one.start, one.end)[shared] == (other.start, other.end)[shared]:
                return any(np.linalg.norm(a[apart] - b[apart]) < self.look.gap_in for a, b in pairs)
        return any(np.min(np.linalg.norm(_along(a)[:, None] - _along(b)[None], axis=-1)) < self.look.pad_in for a, b in pairs)

    @property
    def flows(self) -> list[Link]:
        """The arrows."""
        return [link for link in self.network.links if link.kind is Kind.FLOW]

    def faults(self) -> list[str]:
        """What a reader would trip over: an arrow through something that is not its own, two arrows that touch, a stranger inside a frame."""
        found = [f"the arrow {link.start} to {link.end} runs through {name}" for link in self.flows for name in self.blocked(link)]
        found += [f"the arrows {a.start} to {a.end} and {b.start} to {b.end} touch" for a, b in itertools.combinations(self.flows, 2) if self.touch(a, b)]
        far = [k for k in self.network.links if k.kind is Kind.WEIGHTS and _passes(self.network, k, self.rows)]
        found += [f"the weights {k.start} to {k.end} pass over a row: draw a link that skips a layer as an arrow" for k in far]
        for frame in self.network.frames:
            strangers = [b.name for b in self.network.blocks if b.name not in frame.members and self.rects[b.name].meets(self.rects[frame.name])]
            found += [f"{name} stands inside the frame {frame.name}" for name in strangers]
        return found + self._label_faults()

    def _label_faults(self) -> list[str]:
        """Words on lines that have no clean place, and, in a network with such words, a line through the words beside a block."""
        if not self.labelled:
            return []
        found = []
        if self.labels is None:
            named = ", ".join(f"{k.start} to {k.end}" for k in self.labelled)
            mend = "shorten them, give these rows more room (labelled_in), stack their pieces (pieces_stacked) or set the blocks in another order"
            found.append(f"no clean place for the words on the lines {named}: {mend}")
        worded = [b.name for b in self.network.blocks if b.words and self.network.leaves_weights(b.name)]
        lines = [path for k in self.network.links for path in self._traced(k)]
        crossed = [name for name in worded if any(_crosses(p, self.beside(name)) for p in lines)]
        return found + [f"a line runs through the words beside {name}: shorten them, or give the rows more room (labelled_in, weights_in)" for name in crossed]


def _apart(places: list[list[Rect]], gap: float, taken: tuple[Rect, ...] = ()) -> list[Rect] | None:
    """One place of each list, no two closer than ``gap``, earlier places first; None: there is no such choice."""
    if len(taken) == len(places):
        return list(taken)
    for rect in places[len(taken)]:
        if not any(rect.meets(other.grown(gap)) for other in taken) and (found := _apart(places, gap, (*taken, rect))) is not None:
            return found
    return None


def _along(corners: np.ndarray, points: int = 50) -> np.ndarray:
    """Places along a line with corners, all corners included."""
    steps = np.linspace(0, len(corners) - 1, points * (len(corners) - 1) + 1)
    return np.column_stack([np.interp(steps, np.arange(len(corners)), corners[:, i]) for i in range(2)])


def _crosses(corners: np.ndarray, rect: Rect) -> bool:
    """Whether a line enters a rectangle."""
    x, y = _along(corners).T
    return bool(np.any((x > rect.left) & (x < rect.right) & (y > rect.top) & (y < rect.bottom)))


def _nodes(block: Block, look: Look) -> int:
    """How many places a layer without numbers takes."""
    return min(block.count or 0, look.nodes_drawn)


def _size(block: Block, network: Network, ruler: Ruler, cell: float) -> Size:
    """A block's reach from the middle of its cells."""
    look = ruler.look
    wide, high = ruler.area(block.words)
    if block.shape is Shape.BOX:
        half = wide / 2 + look.pad_in * 1.5
        return Size(half, half, high / 2 + look.pad_in, high / 2 + look.pad_in)
    drawn = len(block.cells) or _nodes(block, look)
    diameter = cell if block.cells else look.node_in
    half = (drawn * (diameter + look.pad_in) - look.pad_in) / 2
    if network.leaves_weights(block.name):
        reach = half + (look.pad_in * 2 + wide if block.words else 0.0)
        return Size(half, reach, max(diameter, high) / 2, max(diameter, high) / 2)
    return Size(max(half, wide / 2), max(half, wide / 2), diameter / 2, diameter / 2 + (look.pad_in + high if block.words else 0.0))


@in_its_fonts
def place(networks: Sequence[Network], look: Look) -> list[Placed]:
    """Works out every place of networks drawn side by side; a row is at the same height in all of them.

    Raises:
        FigureError: there is no network, or one cannot be drawn cleanly; the message names what is in the way.
    """
    if not networks:
        raise FigureError("there is no network to draw: give at least one.")
    ruler, rows = Ruler(look), rows_of(networks)
    cell = max((ruler.width(Words(c.text, bold=True)) for n in networks for b in n.blocks for c in b.cells), default=0.0) + 2 * look.pad_in
    sizes = [{b.name: _size(b, n, ruler, cell) for b in n.blocks} for n in networks]
    last = max(rows.values())
    boxed = [(s, b.name) for n, s in zip(networks, sizes, strict=True) for b in n.blocks if b.shape is Shape.BOX]
    for size, name in boxed:  # the boxes of a row are equally high
        high = max(s[other].up for s, other in boxed if rows[other] == rows[name])
        size[name] = replace(size[name], up=high, down=high)
    ups, downs = ([max((getattr(s[n], side) for s in sizes for n in s if rows[n] == r), default=0.0) for r in range(last + 1)] for side in ("up", "down"))
    height = {0: ups[0] + max(_edges(n, rows, -1, 0) for n in networks) * look.frame_in}
    for r in range(1, last + 1):
        between = [link for n in networks for link in n.links if _between(n, link, rows, r)]
        weights = [link for link in between if link.kind is Kind.WEIGHTS]
        room = look.arrow_in if not weights else look.labelled_in if any(link.words for link in weights) else look.weights_in
        height[r] = height[r - 1] + downs[r - 1] + room + max(_edges(n, rows, r - 1, r) for n in networks) * look.frame_in + ups[r]
    placed = []
    for network, size in zip(networks, sizes, strict=True):
        y = {name: height[rows[name]] for name in size}
        one = Placed(network, rows, size, across(network, rows, size, look), y, cell, look)
        if round_ := tuple(link for link in one.flows if one.blocked(link) and _passes(network, link, rows)):
            one = replace(one, x=across(network, rows, size, look, round_), round_=round_)
        placed.append(one)
    floors = {f.name: max(p.rects[f.name].bottom for p in placed if f in p.network.frames) for one in placed for f in one.network.frames}
    placed = [replace(one, floors=floors) for one in placed]
    if faults := [f"{p.network.title!r}: {fault}" for p in placed for fault in p.faults()]:
        raise FigureError("the architecture cannot be drawn cleanly; change the order of the blocks or what is framed together:\n" + "\n".join(faults))
    return placed


def _between(network: Network, link: Link, rows: dict[str, int], row: int) -> bool:
    """Whether a link comes down into ``row``."""
    return any(rows[m] == row for m in network.members(link.end)) and any(rows[m] < row for m in network.members(link.start))


def _edges(network: Network, rows: dict[str, int], above: int, below: int) -> int:
    """How many frames end or begin between two rows."""
    spans = [(min(rows[m] for m in f.members), max(rows[m] for m in f.members)) for f in network.frames]
    return sum((low <= above <= high) != (low <= below <= high) for low, high in spans)
