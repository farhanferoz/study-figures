import itertools
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Circle

from study_figures.checks import FigureError
from study_figures.look import Look
from study_figures.mixture import Gate, Mixture, draw
from study_figures.network import Block, Cell, Frame, Kind, Link, Network, Shape, Trained, Words

LOOK = Look.load()
INK, SHARED, NORTH, SOUTH, GATE = "#22262b", "#16865c", "#2f6fd0", "#d9730d", "#7b4cc2"
TIMES = "\N{MULTIPLICATION SIGN}"
KEY = (Words("common", SHARED), Words("A's own", NORTH), Words("B's own", SOUTH))


def nodes(name: str, colour: str, texts: tuple[str, ...], *words: str) -> Block:
    return Block(name, Shape.CIRCLE, tuple(Cell(t, colour) for t in texts), tuple(Words(w, colour) for w in words))


def weights(start: str, end: str, colour: str, *words: str) -> Link:
    return Link(start, end, Kind.WEIGHTS, tuple(Words(w, colour, True) for w in words), colour=colour)


BODY = Network(
    "Shared part",
    (
        nodes("x", INK, ("", "", ""), "a day,", "its readings"),
        nodes("h", SHARED, ("", "", ""), "shared nodes"),
        nodes("n", NORTH, ("",), "north's own part"),
        nodes("c", SHARED, ("",), "common part"),
        nodes("s", SOUTH, ("",), "south's own part"),
        nodes("north", NORTH, ("+",), "north's guess"),
        nodes("south", SOUTH, ("+",), "south's guess"),
    ),
    (
        weights("x", "h", SHARED),
        weights("h", "n", NORTH),
        weights("h", "c", SHARED),
        weights("h", "s", SOUTH),
        *(Link(a, b) for a, b in (("n", "north"), ("c", "north"), ("c", "south"), ("s", "south"))),
    ),
)
END = Block("y", Shape.CIRCLE, (Cell("+", INK),), (Words("final"), Words("guess")))
GATE_OF = Gate("Chooser", GATE, ("chance of north", "chance of south"), (f"{TIMES} chance of north", f"{TIMES} chance of south"), ("the Chooser's", "chances"), "the same day")
MODEL = Mixture("A made-up model of two kinds of day", "North and south days follow different rules.", BODY, GATE_OF, END, key=KEY)


def worked() -> tuple[Mixture, dict[tuple[str, str], str]]:
    """A numbered example, a block for each node, every node and line with a number of its own; and the number of each line."""
    blocks = (
        nodes("x0", INK, ("8",)),
        nodes("x1", INK, ("9",)),
        nodes("h0", SHARED, ("17",)),
        nodes("h1", SHARED, ("18",)),
        nodes("n", NORTH, ("27",)),
        nodes("c", SHARED, ("28",)),
        nodes("s", SOUTH, ("29",)),
        nodes("north", NORTH, ("37",)),
        nodes("south", SOUTH, ("38",)),
    )
    weighted = [(a, b, SHARED) for a in ("x0", "x1") for b in ("h0", "h1")] + [(h, p, c) for h in ("h0", "h1") for p, c in (("n", NORTH), ("c", SHARED), ("s", SOUTH))]
    said = {(a, b): f"{TIMES} {number + 1}.5" for number, (a, b, _) in enumerate(weighted)}
    links = [weights(a, b, colour, said[a, b]) for a, b, colour in weighted]
    for a, b, colour in (("n", "north", NORTH), ("c", "north", SHARED), ("c", "south", SHARED), ("s", "south", SOUTH)):
        said[a, b] = f"+ {len(said) + 1}.5"
        links.append(Link(a, b, words=(Words(said[a, b], colour, True),)))
    gate = replace(GATE_OF, outputs=("chance of north: 0.7", "chance of south: 0.3"), gives=(f"{TIMES} 0.7", f"{TIMES} 0.3"), says=("another network", "says"))
    foot = (Words("A number on a line is a weight."),)
    model = replace(MODEL, body=Network("Shared part", blocks, tuple(links)), gate=gate, end=nodes("y", INK, ("41",)), adds=("+ 25.9", "+ 11.4"), key=(), foot=foot)
    return model, said


def test_the_nodes_of_the_additive_model_stand_at_the_approved_places() -> None:
    fig = draw(MODEL, LOOK)
    found = sorted((round(p.center[0], 2), round(p.center[1], 2)) for p in fig.axes[0].patches if isinstance(p, Circle) and p.radius > 0.2)
    plt.close(fig)
    rows, outs = (4.15, 3.2, 2.25), (3.95, 2.45)
    assert found == sorted([(x, y) for x in (0.95, 2.95, 5.35) for y in rows] + [(7.45, y) for y in outs] + [(11.3, 3.2)])


def test_the_key_names_the_lines_inside_the_other_network() -> None:
    fig = draw(MODEL, LOOK)
    found = {t.get_text(): t.get_color() for t in fig.axes[0].texts}
    plt.close(fig)
    assert found["inside Chooser"] == GATE


def test_each_number_of_an_example_stands_on_its_own_line_and_on_no_other() -> None:
    model, said = worked()
    fig = draw(model, LOOK)
    fig.canvas.draw()
    ax = fig.axes[0]
    drawn = {t.get_text(): t for t in ax.texts}
    at = {b.name: np.array(drawn[b.cells[0].text].get_position()) for b in (*model.body.blocks, model.end)}
    segments = {ends: (at[ends[0]], at[ends[1]]) for ends in said}
    for name, adds in zip(("north", "south"), model.adds, strict=True):
        said, segments = said | {(name, "y"): adds}, segments | {(name, "y"): (at[name], at["y"])}
    for ends, text in said.items():
        box = drawn[text].get_window_extent().transformed(ax.transData.inverted())
        under = [other for other, (a, b) in segments.items() if any(box.contains(*(a + t * (b - a))) for t in np.linspace(0, 1, 2000))]
        assert under == [ends], text
    plt.close(fig)


def body(**changes: object) -> Mixture:
    return replace(MODEL, body=replace(BODY, **changes))  # type: ignore[arg-type]


def block(name: str, **changes: object) -> Mixture:
    return body(blocks=tuple(replace(b, **changes) if b.name == name else b for b in BODY.blocks))  # type: ignore[arg-type]


def link(at: int, **changes: object) -> Mixture:
    return body(links=tuple(replace(k, **changes) if i == at else k for i, k in enumerate(BODY.links)))  # type: ignore[arg-type]


def longer(*layers: str) -> Mixture:
    """The model with more layers between the inputs and the parts."""
    names = ("x", *layers, "h")
    extra = tuple(nodes(n, SHARED, ("",)) for n in layers)
    chain = tuple(weights(a, b, SHARED) for a, b in itertools.pairwise(names))
    return body(blocks=(BODY.blocks[0], *extra, *BODY.blocks[1:]), links=(*chain, *BODY.links[1:]))


def numbered(**changes: object) -> Mixture:
    return replace(worked()[0], **changes)  # type: ignore[arg-type]


def unnumbered_line() -> Mixture:
    model = worked()[0]
    return replace(model, body=replace(model.body, links=(replace(model.body.links[0], words=()), *model.body.links[1:])))


def empty_node() -> Mixture:
    model = worked()[0]
    return replace(model, end=nodes("y", INK, ("+",)))


REFUSED = {
    "a line without a number": (unnumbered_line, "has no number while others have one"),
    "a node without a number": (empty_node, "has no number while the lines have them"),
    "a number in a node": (lambda: block("c", cells=(Cell("7", SHARED),)), "holds the number '7'"),
    "no key": (lambda: replace(MODEL, key=()), "there is no key"),
    "a colour not in the key": (lambda: replace(MODEL, key=KEY[1:]), "is not in the key"),
    "a key entry without a line": (lambda: replace(MODEL, key=(*KEY, Words("old", "#000000"))), "no line has its colour"),
    "numbers without a line about them": (lambda: numbered(foot=()), "give a line in foot"),
    "one output": (lambda: replace(MODEL, gate=replace(GATE_OF, outputs=("chance",))), "the outputs of 'Chooser'"),
    "an empty output": (lambda: replace(MODEL, gate=replace(GATE_OF, outputs=("chance", ""))), "the outputs of 'Chooser'"),
    "frames": (lambda: body(frames=(Frame("part", ("h",)),)), "has frames"),
    "a footer": (lambda: body(footer=(Words("more"),)), "has a footer"),
    "training": (lambda: body(training=(Trained("all", "days", 1),)), "who trains what"),
    "a line not used": (lambda: link(0, used=False), "is not used"),
    "a strong line": (lambda: link(0, strong=True), "is strong"),
    "a new line": (lambda: link(4, new=True, words=(Words("more", SHARED),)), "is new"),
    "a new block": (lambda: block("h", new=True), "marked new"),
    "weights without a colour": (lambda: link(0, colour=""), "weights without a colour"),
    "a node without a colour": (lambda: block("c", cells=(Cell("", ""),)), "without a colour"),
    "a box": (lambda: replace(MODEL, end=replace(END, shape=Shape.SQUARE)), "is no circle"),
    "one prediction": (lambda: body(blocks=BODY.blocks[:-1], links=BODY.links[:-2]), "ends in 1 predictions|draws 2"),
    "five nodes in a rank": (lambda: block("h", cells=(Cell("", SHARED),) * 5), "has 5 nodes"),
    "three ranks in between": (lambda: longer("g", "f"), "has 6 ranks"),
    "words on words": (lambda: replace(MODEL, subtitle="x\n\n\n\n"), "lie on"),
    "words on a circle or a line": (lambda: block("c", words=(Words("the part that north days and south days have in common with each other", SHARED),)), "lie on the"),
}


@pytest.mark.parametrize(("model", "message"), REFUSED.values(), ids=REFUSED)
def test_refused(model: object, message: str) -> None:
    with pytest.raises(FigureError, match=message):
        draw(model(), LOOK)  # type: ignore[operator]
