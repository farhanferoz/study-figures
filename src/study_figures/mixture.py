"""One form of drawing: another network says how probable each pattern is, and the probabilities average the predictions.

A model is described with ``Network``, ``Block`` and ``Link``; every place stands in ``mixture.yaml``.
A coloured line is a weight, its colour says whose; a grey arrow passes a value on.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.text import Text

from study_figures.checks import FigureError
from study_figures.look import Look, in_its_fonts
from study_figures.network import Block, Kind, Link, Network, Shape, Words
from study_figures.placing import Rect, _along, _apart, _crosses, rows_of
from study_figures.words import Ruler

DEFAULT_FILE = Path(__file__).with_name("mixture.yaml")
PATTERNS = 2  # the form is defined for two patterns: the two predictions stand above and below the middle line
FIRST_NODES = 2  # ranks before those between the first nodes and the predictions: the inputs and the first nodes


class Side(StrEnum):
    """Where the words of a block stand."""

    ABOVE = "above"
    BELOW = "below"
    BEHIND = "behind"


@dataclass(frozen=True)
class Gate:
    """The other network: ``outputs`` it gives, ``gives`` the words in the box on each way to the end, ``head`` over these boxes.

    ``reads`` and ``passes`` stand at its two arrows; ``says``: words in place of the small picture of a network.
    """

    name: str
    colour: str
    outputs: tuple[str, ...]
    gives: tuple[str, ...]
    head: tuple[str, ...]
    reads: str
    passes: str = ""
    says: tuple[str, ...] = ()


@dataclass(frozen=True)
class Mixture:
    """One picture: the network the patterns use (``body``), the other network (``gate``) and the final prediction (``end``).

    ``adds``: what each prediction adds to the end, with numbers; ``foot``: lines under the picture.
    ``key``: a ``Words`` for each colour of a weight of ``body``; an entry for the lines inside the other network is added to it.
    """

    title: str
    subtitle: str
    body: Network
    gate: Gate
    end: Block
    adds: tuple[str, ...] = ()
    key: tuple[Words, ...] = ()
    foot: tuple[Words, ...] = ()


@dataclass(frozen=True)
class Places:
    """Where the outer parts stand."""

    in_x: float
    in_panel: tuple[float, float]
    gate_end: float
    box_x: float
    box_end: float
    box_wide: float
    end_x: float


@dataclass(frozen=True)
class Form:
    """The settings of ``mixture.yaml``, which says what each one is."""

    page_wide_in: float
    page_high_in: float
    text_size: float
    title_size: float
    heading_size: float
    number_size: float
    sign_size: float
    ink: str
    value_colour: str
    gate_ground: str
    body_ground: str
    input_ground: str
    paper: str
    weight_width: float
    value_width: float
    gate_arrow_width: float
    gate_width: float
    key_width: float
    box_edge_width: float
    arrow_head: float
    key_arrow_head: float
    head_behind_in: float
    circle_in: float
    small_circle_in: float
    circle_text_drop_in: float
    ground_rounding_in: float
    box_half_high_in: float
    box_rounding_in: float
    corner_in: float
    arrow_gap_in: float
    under_circle_in: float
    number_open_in: float
    word_gap_in: float
    samples: int
    node_x: float
    prediction_x: float
    between_x: dict[int, list[float]]
    middle: float
    heights: dict[int, list[float]]
    plain: Places
    numbered: Places
    input_ground_y: tuple[float, float]
    body_panel: tuple[float, float, float, float]
    gate_panel: tuple[float, float, float]
    boxes_panel: tuple[float, float, float]
    left_x: float
    title_y: float
    subtitle_y: float
    body_title: tuple[float, float]
    line_step_in: float
    above_y: float
    below_y: float
    behind_in: float
    input_words_y: float
    prediction_words_in: float
    prediction_words_left_in: float
    end_words_y: float
    head_y: float
    head_step_in: float
    gate_y: float
    gate_name_x: float
    gate_name_with_says_y: float
    gate_columns: list[float]
    gate_layers: list[list[float]]
    outputs_x: float
    outputs_with_says_x: float
    says_places: list[list[float]]
    reads_at: tuple[float, float]
    passes_right_in: float
    passes_y: float
    share_from: float
    share_to: float
    share_step: float
    share_best: float
    clear_x_in: float
    clear_y_in: float
    circle_clear_in: float
    page_edge_x_in: float
    page_edge_y_in: float
    key_head: str
    key_gate: str
    key_value: str
    key_y: float
    key_gap_in: float
    key_sample_in: float
    key_arrow_in: float
    key_after_in: float
    foot_y: float
    foot_step_in: float

    @property
    def shares(self) -> list[float]:
        """The places on a line that words are tried at, the best first."""
        found = np.arange(self.share_from, self.share_to + self.share_step / 2, self.share_step)
        return sorted(found.tolist(), key=lambda share: abs(share - self.share_best))

    @staticmethod
    def load(path: Path = DEFAULT_FILE) -> Form:
        """The settings of a file that names every one of them.

        Raises:
            FigureError: the file names a setting that there is not, or leaves one out.
        """
        settings = yaml.safe_load(path.read_text())
        known = {f.name for f in fields(Form)}
        if unknown := settings.keys() - known:
            raise FigureError(f"{path} sets {sorted(unknown)}, which the form does not have; the settings are {sorted(known)}.")
        if missing := known - settings.keys():
            raise FigureError(f"{path} leaves out {sorted(missing)}: give every setting of the form.")
        return Form(**settings | {name: Places(**settings[name]) for name in ("plain", "numbered")})


@dataclass(frozen=True)
class Node:
    """One circle of the body with its place."""

    block: Block
    cell: int
    rank: int
    x: float
    y: float

    @property
    def at(self) -> np.ndarray:
        """Its centre."""
        return np.array([self.x, self.y])


@dataclass(frozen=True)
class Stroke:
    """One line or arrow, from centre to centre (``ends``) and as it is drawn (``path``)."""

    name: str
    ends: tuple[np.ndarray, np.ndarray]
    path: np.ndarray
    colour: str
    width: float
    arrow: bool = False
    zorder: float = 2.0


@dataclass(frozen=True)
class Said:
    """Words that stand on a line, or beside it: ``after`` the smallest x they may start at."""

    stroke: Stroke
    pieces: tuple[Words, ...]
    after: float = -np.inf
    ground: str | None = None

    @property
    def number(self) -> bool:
        """Whether they are a number, which stands on the line."""
        return _numeric(*(w.text for w in self.pieces))


def _numeric(*texts: str) -> bool:
    """Whether any of the words holds a number: a digit; a "+" is none."""
    return any(c.isdigit() for text in texts for c in text)


def corner(p: Sequence[float], q: Sequence[float], r: Sequence[float], turn: float, samples: int) -> np.ndarray:
    """From p to q to r at right angles, the corner at q rounded."""
    a, b, c = (np.asarray(v, float) for v in (p, q, r))
    before, after = b + (a - b) / np.linalg.norm(a - b) * turn, b + (c - b) / np.linalg.norm(c - b) * turn
    t = np.linspace(0, 1, samples)[:, None]
    return np.concatenate([np.linspace(a, before, samples), (1 - t) ** 2 * before + 2 * t * (1 - t) * b + t**2 * after, np.linspace(after, c, samples)])


def _value_arrow(name: str, start: np.ndarray, end: np.ndarray, form: Form) -> Stroke:
    """A grey arrow from the edge of one circle to the edge of another: it passes a value on."""
    step = (end - start) / np.linalg.norm(end - start)
    path = np.linspace(start + step * form.circle_in, end - step * (form.circle_in + form.arrow_gap_in), form.samples)
    return Stroke(name, (start, end), path, form.value_colour, form.value_width, arrow=True)


class Drawing:
    """The page in inches. Lines are kept and drawn last (``stroke_all``), when it is known what they stop at. ``Rect`` here holds left, low, right, high: y is upwards."""

    def __init__(self, form: Form, look: Look) -> None:
        """A blank page."""
        self.form, self.look = form, look
        self.fig, self.ax = plt.subplots(figsize=(form.page_wide_in, form.page_high_in))
        self.ax.set(xlim=(0, form.page_wide_in), ylim=(0, form.page_high_in))
        self.ax.axis("off")
        self.fig.subplots_adjust(0, 0, 1, 1)
        self.texts: list[tuple[Text, tuple[str, ...]]] = []
        self.strokes: list[Stroke] = []
        self.circles: list[tuple[float, float, float]] = []
        self.holes: list[Rect] = []

    def panel(self, left: float, low: float, right: float, high: float, face: str) -> None:
        """A pale ground."""
        style = f"round,pad=0,rounding_size={self.form.ground_rounding_in}"
        self.ax.add_patch(FancyBboxPatch((left, low), right - left, high - low, boxstyle=style, facecolor=face, edgecolor="none", zorder=0))

    def say(self, x: float, y: float, text: str, colour: str | None = None, bold: bool = False, ha: str = "center", size: float | None = None, on: tuple[str, ...] = ()) -> None:
        """Words; ``on``: the lines they may stand on."""
        drawn = self.ax.text(x, y, text, color=colour or self.form.ink, weight="bold" if bold else "normal", ha=ha, va="center", fontsize=size or self.form.text_size, zorder=8)
        self.texts.append((drawn, on))

    def words(self, x: float, y: float, words: Words, ha: str = "center", colour: str | None = None) -> None:
        """A line of words of a description."""
        self.say(x, y, words.text, words.colour or colour, words.bold, ha, words.size)

    def extent(self, text: Text) -> Rect:
        """What a drawn text takes on the page."""
        box = text.get_window_extent().transformed(self.ax.transData.inverted())
        return Rect(box.x0, box.y0, box.x1, box.y1)

    def box(self, x: float, y: float, text: str, colour: str, wide: float, on: tuple[str, ...]) -> None:
        """A box with words, on a line that stops at it."""
        high, style = self.form.box_half_high_in, f"round,pad=0,rounding_size={self.form.box_rounding_in}"
        patch = FancyBboxPatch((x - wide / 2, y - high), wide, 2 * high, boxstyle=style, facecolor=self.form.paper, edgecolor=colour, lw=self.form.box_edge_width, zorder=6)
        self.ax.add_patch(patch)
        self.holes.append(Rect(x - wide / 2, y - high, x + wide / 2, y + high))
        self.say(x, y, text, colour, True, on=on)

    def circle(self, x: float, y: float, colour: str, radius: float, text: str = "") -> None:
        """A circle, with what it gives."""
        self.ax.add_patch(Circle((x, y), radius, facecolor=colour, edgecolor="none", zorder=5))
        if text:
            size = self.form.number_size if _numeric(text) else self.form.sign_size
            self.ax.text(x, y - self.form.circle_text_drop_in, text, color=self.form.paper, weight="bold", ha="center", va="center", fontsize=size, zorder=8)
        self.circles.append((x, y, radius))

    def line(self, stroke: Stroke) -> None:
        """Keeps a line, to be drawn by ``stroke_all``."""
        self.strokes.append(stroke)

    def _pieces(self, path: np.ndarray) -> list[np.ndarray]:
        """The parts of a line that lie under no circle and in no hole."""
        dense = _along(path, self.form.samples)
        free = np.ones(len(dense), bool)
        for x, y, radius in self.circles:
            free &= np.hypot(dense[:, 0] - x, dense[:, 1] - y) >= radius - self.form.under_circle_in
        for hole in self.holes:
            free &= ~((dense[:, 0] > hole.left) & (dense[:, 0] < hole.right) & (dense[:, 1] > hole.top) & (dense[:, 1] < hole.bottom))
        cuts = np.flatnonzero(np.diff(free.astype(int))) + 1
        return [piece for piece, keep in zip(np.split(dense, cuts), np.split(free, cuts), strict=True) if keep[0] and len(piece) > 1]

    def stroke_all(self) -> None:
        """Draws every kept line, stopped at circles and boxes and open where a number stands."""
        for stroke in self.strokes:
            path = stroke.path
            if stroke.arrow:
                behind = np.linalg.norm(path - path[-1], axis=1) > self.form.head_behind_in
                head = {"arrowstyle": "-|>", "color": stroke.colour, "lw": stroke.width, "shrinkA": 0, "shrinkB": 0, "mutation_scale": self.form.arrow_head}
                self.ax.annotate("", path[-1], path[behind][-1], arrowprops=head, zorder=stroke.zorder)
                path = path[behind]
            for piece in self._pieces(path):
                self.ax.plot(*piece.T, color=stroke.colour, lw=stroke.width, zorder=stroke.zorder, solid_capstyle="butt")

    def key(self, entries: Sequence[Words]) -> None:
        """What each line is, one after another, each as wide as its words; the last: what the grey arrows do."""
        form, x, y = self.form, self.form.left_x, self.form.key_y

        def put(text: str, colour: str) -> None:
            nonlocal x
            self.say(x, y, text, colour, ha="left")
            self.fig.canvas.draw()
            x = self.extent(self.texts[-1][0]).right

        put(form.key_head, self.look.grey)
        for colour, text, arrow in (*((w.colour or form.ink, w.text, False) for w in entries), (form.value_colour, form.key_value, True)):
            x += form.key_gap_in
            if arrow:
                head = {"arrowstyle": "-|>", "color": colour, "lw": form.value_width, "shrinkA": 0, "shrinkB": 0, "mutation_scale": form.key_arrow_head}
                self.ax.annotate("", (x + form.key_arrow_in, y), (x, y), arrowprops=head)
            else:
                self.ax.plot([x, x + form.key_sample_in], [y, y], color=colour, lw=form.key_width, solid_capstyle="round")
            x += form.key_after_in
            put(text, colour)


def _refused(model: Mixture, faults: Sequence[str]) -> FigureError:
    return FigureError(f"{model.title!r} cannot be drawn:\n" + "\n".join(faults))


def _part_faults(model: Mixture) -> list[str]:
    """What the form does not draw."""
    body = model.body
    found = [f"the body has {what}: leave it out" for what, there in (("frames", body.frames), ("a footer", body.footer), ("a table of who trains what", body.training)) if there]
    for block in (*body.blocks, model.end):
        if block.shape is not Shape.CIRCLE:
            found.append(f"{block.name!r} is no circle: the form draws circles only")
        elif not block.cells or any(not c.colour for c in block.cells):
            found.append(f"{block.name!r} has a circle without a colour: give every node a Cell with its colour")
        if block.new:
            found.append(f"{block.name!r} is marked new: the form marks nothing")
    if len(model.end.cells) != 1:
        found.append(f"the end {model.end.name!r} has {len(model.end.cells)} nodes: give it one")
    for link in body.links:
        called = f"the link {link.start!r} to {link.end!r}"
        found += [f"{called} is {what}: the form draws no such line" for what, there in (("not used", not link.used), ("strong", link.strong), ("new", link.new)) if there]
        if link.kind is Kind.WEIGHTS and not link.colour:
            found.append(f"{called} has weights without a colour: say whose they are by a colour")
        if link.kind is Kind.FLOW and any(len(body.block(n).cells) != 1 for n in (link.start, link.end)):
            found.append(f"{called} is an arrow between blocks of several nodes: give each node a block of its own")
    return found


def _ranks(model: Mixture, form: Form) -> list[list[tuple[Block, int]]]:
    """The nodes of each rank, as (block, cell), from the inputs to the predictions.

    Raises:
        FigureError: the ranks or the nodes in them are not what the form draws.
    """
    rows = rows_of([model.body])
    ranks = [[(b, i) for b in model.body.blocks if rows[b.name] == r for i in range(len(b.cells))] for r in range(max(rows.values()) + 1)]
    faults = []
    if len(ranks) - 1 < FIRST_NODES or len(ranks) - 1 - FIRST_NODES not in form.between_x:
        most = FIRST_NODES + max(form.between_x) + 1
        faults.append(f"the body has {len(ranks)} ranks (inputs, layers, predictions): the form draws {FIRST_NODES + 1} to {most}; join layers or add one")
    faults += [f"rank {r} has {len(nodes)} nodes: at most {max(form.heights)} stand under each other" for r, nodes in enumerate(ranks) if len(nodes) > max(form.heights)]
    last = ranks[-1]
    if len(last) != PATTERNS or len({b.name for b, _ in last}) != PATTERNS:
        faults.append(f"the body ends in {len(last)} predictions: the form draws {PATTERNS}, each a block of one node")
    if faults:
        raise _refused(model, faults)
    return ranks


def _numbered(model: Mixture) -> bool:
    """Whether a number stands on any line."""
    return _numeric(*(w.text for k in model.body.links for w in k.pieces()), *model.adds)


def _number_faults(model: Mixture) -> list[str]:
    """Numbers on some lines only, or in circles where the lines have none and the other way round."""
    numbered, found = _numbered(model), []
    if numbered:
        without = [f"{k.start!r} to {k.end!r}" for k in model.body.links if not _numeric(*(w.text for w in k.pieces()))]
        found += [f"the line {line} has no number while others have one: give every line its number, or none" for line in without]
        if any(model.adds) and not all(_numeric(a) for a in model.adds):
            found.append("one prediction adds a number to the end and the other does not: give both, or neither")
    for block in (*model.body.blocks, model.end):
        for cell in block.cells:
            if numbered and not _numeric(cell.text):
                found.append(f"the node {block.name!r} has no number while the lines have them: write what it gives")
            elif not numbered and _numeric(cell.text):
                found.append(f"the node {block.name!r} holds the number {cell.text!r} while no line has one: a reader cannot tell what it is; drop it, or number the lines")
    return found


def _key_faults(model: Mixture) -> list[str]:
    """Without numbers a key that names each colour of a weight and no other; with them a line under the picture that says what a number is."""
    if _numbered(model):
        return [] if model.foot else ["numbers stand on the lines and nothing under the picture says what one is: give a line in foot"]
    used = {k.colour for k in model.body.links if k.kind is Kind.WEIGHTS and k.colour}
    named = {w.colour for w in model.key}
    if not model.key:
        return ["there is no key: give a Words for each colour of a weight, in that colour"]
    found = [f"the colour {c} of a weight is not in the key: add a Words in that colour" for c in sorted(used - named)]
    return found + [f"the key names {w.text!r}, but no line has its colour: drop it, or correct the colour" for w in model.key if w.colour not in used]


def _gate_faults(model: Mixture, form: Form) -> list[str]:
    """Outputs, boxes or additions that are not one for each prediction."""
    gate, found = model.gate, []
    for what, given in (("outputs", gate.outputs), ("gives", gate.gives)):
        if len(given) != PATTERNS or not all(text.strip() for text in given):
            found.append(f"the {what} of {gate.name!r} are {given}: give {PATTERNS}, one for each prediction, none empty")
    if model.adds and len(model.adds) != PATTERNS:
        found.append(f"adds holds {len(model.adds)} entries: give {PATTERNS}, one for each prediction, or none")
    if len(gate.says) > len(form.says_places):
        found.append(f"{gate.name!r} says {len(gate.says)} pieces of words: at most {len(form.says_places)} have a place")
    return found


def _nodes(ranks: list[list[tuple[Block, int]]], form: Form, at: Places) -> list[list[Node]]:
    """The place of every node: its rank says how far along, the number of nodes in its rank how high."""
    last = len(ranks) - 1
    along = [at.in_x, form.node_x, *form.between_x[last - FIRST_NODES], form.prediction_x]
    return [[Node(block, cell, r, along[r], form.middle + h) for (block, cell), h in zip(nodes, form.heights[len(nodes)], strict=True)] for r, nodes in enumerate(ranks)]


def _side(block: Block, rank: list[Block]) -> Side:
    """First of its rank above, last below, one in between behind it, alone below."""
    if len(rank) == 1 or block == rank[-1]:
        return Side.BELOW
    return Side.ABOVE if block == rank[0] else Side.BEHIND


def _block_words(d: Drawing, nodes: list[list[Node]]) -> None:
    """The words of the layers between the inputs and the predictions."""
    form = d.form
    for rank in nodes[1:-1]:
        blocks = list(dict.fromkeys(n.block for n in rank))
        for block in blocks:
            mine = [n for n in rank if n.block == block]
            x, count, side = mine[0].x, len(block.words), _side(block, blocks)
            for i, words in enumerate(block.words):
                if side is Side.BEHIND:
                    y = float(np.mean([n.y for n in mine])) + form.line_step_in * ((count - 1) / 2 - i)
                    d.words(x + form.behind_in, y, words, ha="left")
                elif side is Side.ABOVE:
                    d.words(x, form.above_y + form.line_step_in * (count - 1 - i), words)
                else:
                    d.words(x, form.below_y - form.line_step_in * i, words)


def _gate(d: Drawing, model: Mixture, at: Places) -> None:
    """The other network, or what it says, and the two arrows that lead to and from it."""
    form, gate = d.form, model.gate
    left, low, high = form.gate_panel
    d.panel(left, low, at.gate_end, high, form.gate_ground)
    d.say(form.gate_name_x, form.gate_name_with_says_y if gate.says else form.gate_y, gate.name, gate.colour, True, size=form.heading_size)
    outputs_x = form.outputs_with_says_x if gate.says else form.outputs_x
    if gate.says:  # no lines: the box says what the network is
        for (x, y), words in zip(form.says_places, gate.says, strict=False):
            d.say(x, y, words, gate.colour, ha="left")
    else:
        layers = [[(x, form.gate_y + dy) for dy in heights] for x, heights in zip(form.gate_columns, form.gate_layers, strict=True)]
        for one_layer, next_layer in itertools.pairwise(layers):
            for one, other in itertools.product(one_layer, next_layer):
                ends = (np.array(one), np.array(other))
                d.line(Stroke(f"{gate.name}'s weights", ends, np.linspace(*ends, form.samples), gate.colour, form.gate_width, zorder=1))
        for x, y in itertools.chain(*layers):
            d.circle(x, y, gate.colour, form.small_circle_in)
    for dy, words in zip(form.gate_layers[-1], gate.outputs, strict=True):
        d.say(outputs_x, form.gate_y + dy, words, gate.colour, ha="left")
    if gate.passes:
        d.say(at.box_x + form.passes_right_in, form.passes_y, gate.passes, gate.colour, True, ha="left")
    top = form.input_ground_y[1]
    panel_top = form.boxes_panel[2]
    for name, corners, words in (
        ("x to the other network", ((at.in_x, top), (at.in_x, form.gate_y), (left, form.gate_y)), gate.reads),
        ("the other network to its boxes", ((at.gate_end, form.gate_y), (at.box_x, form.gate_y), (at.box_x, panel_top)), ""),
    ):
        path = corner(*corners, form.corner_in, form.samples)
        d.line(Stroke(name, (path[0], path[-1]), path, form.value_colour, form.gate_arrow_width, arrow=True))
        if words:
            d.say(*form.reads_at, words, form.value_colour)


def _grounds(d: Drawing, model: Mixture, at: Places) -> None:
    """The grounds, the titles and the words over the boxes."""
    form, gate = d.form, model.gate
    left, low, high = form.boxes_panel
    d.panel(left, low, at.box_end, high, form.gate_ground)
    d.panel(at.in_panel[0], form.input_ground_y[0], at.in_panel[1], form.input_ground_y[1], form.input_ground)
    d.panel(*form.body_panel, form.body_ground)
    d.say(form.left_x, form.title_y, model.title, bold=True, ha="left", size=form.title_size)
    d.say(form.left_x, form.subtitle_y, model.subtitle, d.look.grey, ha="left")
    d.say(*form.body_title, model.body.title, bold=True, ha="left", size=form.heading_size)
    for i, words in enumerate(gate.head):
        d.say(at.box_x, form.head_y - form.head_step_in * i, words, gate.colour, True)


def _ends(d: Drawing, model: Mixture, nodes: list[list[Node]], at: Places) -> list[Said]:
    """Predictions, the boxes on their ways to the end, and the end; returns what is added on these ways."""
    form, gate = d.form, model.gate
    end = np.array([at.end_x, form.middle])
    said = []
    for i, node in enumerate(nodes[-1]):
        outward = 1 if i == 0 else -1  # the first stands above the middle line
        for j, words in enumerate(node.block.words):
            d.words(node.x - form.prediction_words_left_in, node.y + outward * (form.prediction_words_in + form.line_step_in * j), words)
        stroke = _value_arrow(f"{node.block.name} to the end", node.at, end, form)
        d.line(stroke)
        y = node.y + (form.middle - node.y) * (at.box_x - node.x) / (at.end_x - node.x)
        d.box(at.box_x, y, gate.gives[i], gate.colour, at.box_wide, on=(stroke.name,))
        if model.adds and model.adds[i]:
            colour = node.block.cells[node.cell].colour
            said.append(Said(stroke, (Words(model.adds[i], colour, bold=True),), after=at.box_x + at.box_wide / 2, ground=form.paper))
    cell = model.end.cells[0]
    d.circle(at.end_x, form.middle, str(cell.colour), form.circle_in, cell.text)
    for j, words in enumerate(model.end.words):
        d.words(at.end_x, form.end_words_y - form.line_step_in * j, words)
    return said


def _body(d: Drawing, model: Mixture, nodes: list[list[Node]]) -> list[Said]:
    """The circles of the body and its lines; returns what stands on them."""
    form, body = d.form, model.body
    every = [n for rank in nodes for n in rank]
    for n in every:
        cell = n.block.cells[n.cell]
        d.circle(n.x, n.y, str(cell.colour), form.circle_in, cell.text)
    said = []
    for number, link in enumerate(body.links):
        starts, stops = ([n for n in every if n.block.name == name] for name in (link.start, link.end))
        for one, other in itertools.product(starts, stops):
            stroke = _stroke(link, number, one, other, form)
            d.line(stroke)
            if link.words:
                colour = one.block.cells[one.cell].colour if link.kind is Kind.FLOW else None
                said.append(Said(stroke, tuple(w if w.colour else Words(w.text, colour, w.bold, w.size) for w in link.pieces())))
    return said


def _stroke(link: Link, number: int, one: Node, other: Node, form: Form) -> Stroke:
    """A line with weights, or a grey arrow."""
    name = f"link {number}: {link.start} {one.cell} to {link.end} {other.cell}"
    if link.kind is Kind.FLOW:
        return _value_arrow(name, one.at, other.at, form)
    ends = (one.at, other.at)
    return Stroke(name, ends, np.linspace(*ends, form.samples), str(link.colour), form.weight_width, zorder=1)


def _sizes(d: Drawing, ruler: Ruler, said: Said) -> list[tuple[float, float]]:
    """Width and height of each of the words of a line, with what they keep from lines."""
    form = d.form
    boxes = [ruler.drawn(Words(w.text, bold=w.bold, size=w.size or form.text_size)) for w in said.pieces]
    return [(w + 2 * form.clear_x_in, h + 2 * form.clear_y_in) for w, h in boxes]


def _candidates(d: Drawing, said: Said, sizes: list[tuple[float, float]], taken: list[Rect]) -> list[Rect]:
    """Every clean place of the words of a line, the best first: a number on it, other words beside it, on the outer side.

    Each of several pieces stands clear by itself; the returned place is what holds them all.
    """
    form, (a, b) = d.form, said.stroke.ends
    outward = 1 if (a[1] + b[1]) / 2 >= form.middle - form.clear_y_in else -1
    slope = abs((b[1] - a[1]) / (b[0] - a[0]))
    offsets = [form.line_step_in * ((len(sizes) - 1) / 2 - j) for j in range(len(sizes))]
    # how far from its own line the middle of the pieces stands, so that every piece clears it at both its ends
    away = 0.0 if said.number else max(slope * wide / 2 + high / 2 - outward * dy for (wide, high), dy in zip(sizes, offsets, strict=True))
    others = [s.path for s in d.strokes if s.name != said.stroke.name]
    found = []
    for share in form.shares:
        x, y = (float(v) for v in a + share * (b - a))
        y += outward * away
        rects = [Rect(x - wide / 2, y + dy - high / 2, x + wide / 2, y + dy + high / 2) for (wide, high), dy in zip(sizes, offsets, strict=True)]
        if all(
            r.left > max(form.page_edge_x_in, said.after)
            and r.right < form.page_wide_in - form.page_edge_x_in
            and not any(map(r.meets, taken))
            and not any(_crosses(p, r) for p in others)
            for r in rects
        ):
            found.append(Rect(min(r.left for r in rects), min(r.top for r in rects), max(r.right for r in rects), max(r.bottom for r in rects)))
    return found


def _line_words(d: Drawing, said: list[Said], ruler: Ruler) -> None:
    """Places the words of all lines at once and opens each line where its number stands.

    Raises:
        FigureError: there is no clean place for all of them.
    """
    if not said:
        return
    form = d.form
    d.fig.canvas.draw()
    taken = [d.extent(t).grown(form.word_gap_in) for t, _ in d.texts] + d.holes
    taken += [Rect(x - r, y - r, x + r, y + r).grown(form.circle_clear_in) for x, y, r in d.circles]
    places = [_candidates(d, s, _sizes(d, ruler, s), taken) for s in said]
    order = sorted(range(len(said)), key=lambda i: len(places[i]))  # the hardest first
    chosen = _apart([places[i] for i in order], form.word_gap_in) if all(places) else None
    if chosen is None:
        worst = [said[i].stroke.name for i in order if not places[i]] or [said[i].stroke.name for i in order]
        raise FigureError(f"no clean place for the words on the lines {worst}: shorten them.")
    for i, rect in zip(order, chosen, strict=True):
        one, count = said[i], len(said[i].pieces)
        for j, words in enumerate(one.pieces):
            y = (rect.top + rect.bottom) / 2 + form.line_step_in * ((count - 1) / 2 - j)
            d.say(rect.centre, y, words.text, words.colour, words.bold, size=words.size, on=(one.stroke.name,))
            if one.number:
                d.fig.canvas.draw()
                hole = d.extent(d.texts[-1][0]).grown(form.number_open_in)
                d.holes.append(hole)
                if one.ground:
                    d.ax.add_patch(Rectangle((hole.left, hole.top), hole.right - hole.left, hole.bottom - hole.top, facecolor=one.ground, edgecolor="none", zorder=4))


def checked(d: Drawing, model: Mixture) -> None:
    """Refuses every word that lies on another word, on a line that is not its own, on a circle, or off the page.

    Raises:
        FigureError: naming each.
    """
    form = d.form
    d.fig.canvas.draw()
    placed = [(t.get_text(), d.extent(t), on) for t, on in d.texts]
    faults = [f"the words {one!r} lie on the words {other!r}" for (one, r, _), (other, q, _) in itertools.combinations(placed, 2) if r.meets(q)]
    for text, r, on in placed:
        low, high = form.page_edge_y_in, form.page_high_in - form.page_edge_y_in
        if r.left < form.page_edge_x_in or r.right > form.page_wide_in - form.page_edge_x_in or r.top < low or r.bottom > high:
            faults.append(f"the words {text!r} leave the page")
        near = Rect(r.left - form.clear_x_in, r.top - form.clear_y_in, r.right + form.clear_x_in, r.bottom + form.clear_y_in)
        faults += sorted({f"the words {text!r} lie on the line {s.name}" for s in d.strokes if s.name not in on and _crosses(s.path, near)})
        for x, y, radius in d.circles:
            if np.hypot(max(r.left - x, 0, x - r.right), max(r.top - y, 0, y - r.bottom)) < radius + form.circle_clear_in:
                faults.append(f"the words {text!r} lie on the circle at ({x:.2f}, {y:.2f})")
    if faults:
        raise _refused(model, [*faults, "shorten the words that are named"])


@in_its_fonts
def draw(model: Mixture, look: Look) -> Figure:
    """The picture of one model, to be written with ``study_figures.save.save``.

    Raises:
        FigureError: the model has what the form does not draw, or its words do not fit; the message names it and what to change.
    """
    form = Form.load()
    if faults := _part_faults(model):
        raise _refused(model, faults)
    ranks = _ranks(model, form)
    if faults := [*_number_faults(model), *_key_faults(model), *_gate_faults(model, form)]:
        raise _refused(model, faults)
    at = form.numbered if _numbered(model) else form.plain
    nodes = _nodes(ranks, form, at)
    d = Drawing(form, look)
    try:
        _grounds(d, model, at)
        _gate(d, model, at)
        said = _body(d, model, nodes) + _ends(d, model, nodes, at)
        _block_words(d, nodes)
        inputs = [w for block in dict.fromkeys(n.block for n in nodes[0]) for w in block.words]
        for i, words in enumerate(inputs):
            d.words(at.in_x, form.input_words_y - form.line_step_in * i, words)
        if model.key:
            inside = () if model.gate.says else (Words(form.key_gate.format(name=model.gate.name), model.gate.colour),)
            d.key((*model.key, *inside))
        for i, words in enumerate(model.foot):
            d.words(form.left_x, form.foot_y - form.foot_step_in * i, words, ha="left", colour=look.grey)
        _line_words(d, said, Ruler(look, d.fig))
        checked(d, model)
        d.stroke_all()
    except FigureError:
        plt.close(d.fig)
        raise
    return d.fig
