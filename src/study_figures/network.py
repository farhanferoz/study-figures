"""What an architecture is described with: blocks, the links between them, the frames around them. Nothing here has a position, a size or a row."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from study_figures.checks import FigureError


class Shape(StrEnum):
    """What a block's outline says about where its content comes from."""

    CIRCLE = "circle"  # the network computes it
    SQUARE = "square"  # a number that the network does not give
    BOX = "box"  # words: a source, a result


class Kind(StrEnum):
    """What a link stands for."""

    WEIGHTS = "weights"  # a line from every node to every node
    FLOW = "flow"  # an arrow


@dataclass(frozen=True)
class Words:
    """One line of words; no colour given: ink."""

    text: str
    colour: str | None = None
    bold: bool = False
    size: float | None = None  # points; not given: the look's text size


@dataclass(frozen=True)
class Cell:
    """One node or number of a block; its colour is what it belongs to (a class)."""

    text: str = ""
    colour: str | None = None


@dataclass(frozen=True)
class Block:
    """A layer, a row of numbers or a box, with its words: inside a box, beside a block that weights leave, else below it."""

    name: str
    shape: Shape
    cells: tuple[Cell, ...] = ()
    words: tuple[Words, ...] = ()
    count: int | None = None  # how many nodes the layer has, when they are drawn without numbers
    new: bool = False  # the one thing in which the model differs from the one beside it: a pale ground behind it

    def __post_init__(self) -> None:
        """Refuses a block that nothing would be drawn of, or only a part.

        Raises:
            FigureError: a box without words, or a layer that has not either numbers or a count of its nodes.
        """
        if self.shape is Shape.BOX and (not self.words or self.cells or self.count):
            raise FigureError(f"the box {self.name!r} holds words and nothing else: give it words, or draw its numbers as squares.")
        if self.shape is not Shape.BOX and bool(self.cells) == bool(self.count):
            raise FigureError(f"{self.name!r} needs either its numbers (cells) or how many nodes it has (count, 1 or more).")


@dataclass(frozen=True)
class Frame:
    """Blocks that belong together; a link can start or end at them: a pale ground around them if one ends there, else a bracket under them."""

    name: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class Link:
    """From one block or frame to another, with words on it if it needs them: pieces of words stand beside each other, each in its own colour."""

    start: str
    end: str
    kind: Kind = Kind.FLOW
    words: str | tuple[Words, ...] = ""
    strong: bool = False  # what the figure is about, against everything else
    colour: str | None = None  # of the line; not given: the look's
    used: bool = True  # False: pale and dashed
    new: bool = False  # the one thing in which the model differs from the one beside it: a pale ground behind its words

    def pieces(self, colour: str | None = None) -> tuple[Words, ...]:
        """Its words as pieces; plain words take ``colour``."""
        if isinstance(self.words, str):
            return (Words(self.words, colour),) if self.words else ()
        return self.words


@dataclass(frozen=True)
class Trained:
    """One line of the table under a network: a part of it, the rows that part learns from, and in which step."""

    part: Words
    rows: Words
    step: int = 1

    def __post_init__(self) -> None:
        """Refuses a step before the first.

        Raises:
            FigureError: the step is under 1.
        """
        if self.step < 1:
            raise FigureError(f"{self.part.text!r} is trained in step {self.step}: count the steps from 1.")


@dataclass(frozen=True)
class Network:
    """One network: its blocks (in a row they stand in this order), links and frames, the lines under it and the table of who trains what."""

    title: str
    blocks: tuple[Block, ...]
    links: tuple[Link, ...]
    frames: tuple[Frame, ...] = ()
    footer: tuple[Words, ...] = ()
    training: tuple[Trained, ...] = ()

    def __post_init__(self) -> None:
        """Refuses a description that contradicts itself.

        Raises:
            FigureError: naming what is wrong and what to change.
        """
        if faults := [*self._name_faults(), *self._link_faults()]:
            raise FigureError(f"{self.title!r} cannot be drawn as described:\n" + "\n".join(faults))

    def _name_faults(self) -> list[str]:
        """Names used twice, and frames that hold nothing, something unknown, or a part of another frame."""
        blocks = [b.name for b in self.blocks]
        names = [*blocks, *(f.name for f in self.frames)]
        found = [f"{name!r} names two things: a block or frame needs a name of its own" for name in sorted({n for n in names if names.count(n) > 1})]
        found += [f"the frame {f.name!r} holds nothing: name its blocks" for f in self.frames if not f.members]
        found += [f"the frame {f.name!r} names {m!r}, which is no block here: correct the name or add the block" for f in self.frames for m in f.members if m not in blocks]
        for one, other in itertools.combinations(self.frames, 2):
            shared = set(one.members) & set(other.members)
            if shared and shared not in (set(one.members), set(other.members)):
                found.append(f"the frames {one.name!r} and {other.name!r} share only a part of what they hold: put one wholly inside the other, or keep them apart")
        return found

    def _link_faults(self) -> list[str]:
        """Links to something unknown or into their own frame, weights that do not join two layers, and blocks that no link reaches."""
        circles = {b.name for b in self.blocks if b.shape is Shape.CIRCLE}
        known, linked, found = {b.name for b in self.blocks} | {f.name for f in self.frames}, set[str](), []
        for link in self.links:
            called = f"the link {link.start!r} to {link.end!r}"
            found += [f"{called} names {n!r}, which is no block or frame here: correct the name or add the block" for n in (link.start, link.end) if n not in known]
            starts, ends = set(self.members(link.start)), set(self.members(link.end))
            if starts & ends:
                found.append(f"{called} starts inside its own end: link the blocks themselves")
            if link.kind is Kind.WEIGHTS and not {link.start, link.end} <= circles:
                found.append(f"{called} has weights, which join two layers of circles: draw it as an arrow")
            if link.kind is Kind.WEIGHTS and link.words and not all(self._one_node(end) for end in (link.start, link.end)):
                found.append(f"{called} has words on weights between layers of several nodes: give each node a block of its own, or say it in the words of a block")
            if link.new and not link.words:
                found.append(f"{called} is marked new but has no words to mark: give it words, or mark a block")
            linked |= starts | ends
        return found + [f"no link reaches {b.name!r}: link it, or say it in the words of another block" for b in self.blocks if b.name not in linked]

    def _one_node(self, name: str) -> bool:
        """Whether a name is a block of one node."""
        return any(b.name == name and (len(b.cells) == 1 or b.count == 1) for b in self.blocks)

    def block(self, name: str) -> Block:
        """The block of this name."""
        return next(b for b in self.blocks if b.name == name)

    def members(self, name: str) -> tuple[str, ...]:
        """The blocks a name stands for: a frame's members, or the block itself."""
        return next((f.members for f in self.frames if f.name == name), (name,))

    def grounded(self, frame: Frame) -> bool:
        """Whether something comes into the frame as a whole."""
        return any(link.end == frame.name for link in self.links)

    def leaves_weights(self, name: str) -> bool:
        """Whether weights leave this block."""
        return any(link.start == name and link.kind is Kind.WEIGHTS for link in self.links)


def numbers(name: str, shape: Shape, values: Sequence[float], colours: Sequence[str], words: tuple[Words, ...], write: Callable[[float], str] = "{:.1f}".format) -> Block:
    """A block of numbers, one for each class (or whatever the colours stand for)."""
    return Block(name, shape, tuple(Cell(write(v), c) for v, c in zip(values, colours, strict=True)), words)
