"""The places are worked out from the links alone, and what cannot be drawn cleanly is refused with the thing in the way named."""

import dataclasses
import itertools
import random

import matplotlib.pyplot as plt
import pytest

from study_figures.architecture import draw
from study_figures.checks import FigureError
from study_figures.look import Look
from study_figures.network import Block, Frame, Kind, Link, Network, Shape, Words, numbers
from study_figures.placing import Rect, place, rows_of

LOOK = Look.load()
COLOURS = LOOK.series[:3]


def box(name: str, words: str = "") -> Block:
    return Block(name, Shape.BOX, words=(Words(words or name),))


def numbers_and_count() -> Block:
    return Block("both", Shape.CIRCLE, numbers("", Shape.CIRCLE, [1.0, 2.0], COLOURS[:2], ()).cells, count=9)


def branches() -> Network:
    """An input, a layer, two sets of outputs, a number worked out from the second, and a result from all three."""
    blocks = (
        Block("input", Shape.CIRCLE, count=1),
        Block("layer", Shape.CIRCLE, count=32),
        numbers("p", Shape.CIRCLE, [0.2, 0.5, 0.3], COLOURS, ()),
        numbers("m", Shape.CIRCLE, [0.7, 1.5, 2.2], COLOURS, ()),
        numbers("s", Shape.SQUARE, [0.2, 0.3, 0.2], COLOURS, ()),
        box("result"),
    )
    links = (*(Link(a, b, Kind.WEIGHTS) for a, b in (("input", "layer"), ("layer", "p"), ("layer", "m"))), Link("m", "s"), Link("all", "result"))
    return Network("branches", blocks, links, (Frame("all", ("p", "m", "s")),))


def test_two_branches_are_mirror_images_and_a_chain_is_straight() -> None:
    x = place([branches()], LOOK)[0].x
    assert x["input"] == pytest.approx(x["layer"], abs=1e-3)
    assert x["layer"] - x["p"] == pytest.approx(x["m"] - x["layer"], abs=1e-3)
    assert x["s"] == pytest.approx(x["m"], abs=1e-3)
    assert x["result"] == pytest.approx(x["layer"], abs=1e-3)


def test_the_same_name_is_the_same_row_and_a_source_stands_just_above_its_first_use() -> None:
    other = Network(
        "values from elsewhere",
        (*branches().blocks, box("source")),
        (*(link for link in branches().links if link.end != "m" and link.start != "m"), Link("source", "values")),
        (*branches().frames, Frame("values", ("m", "s"))),
    )
    rows = rows_of([other, branches()])
    assert rows == {"input": 0, "layer": 1, "source": 1, "p": 2, "m": 2, "s": 3, "result": 4}
    left, right = place([other, branches()], LOOK)
    assert left.rects["all"].bottom == right.rects["all"].bottom  # though only one of them holds a second frame
    assert left.y["s"] == right.y["s"]
    assert left.x["s"] == pytest.approx(left.x["m"], abs=1e-3)  # no link of its own: the middle of its innermost frame


def test_nothing_overlaps_in_random_layered_networks() -> None:
    rng = random.Random(1)
    for _ in range(20):
        layers = [[f"{i}{j}" for j in range(rng.randint(1, 4))] for i in range(4)]
        links = [Link(rng.choice(above), name) for above, below in itertools.pairwise(layers) for name in below]
        used = {link.start for link in links} | {link.end for link in links}
        blocks = tuple(box(name, "w" * rng.randint(1, 12)) for layer in layers for name in layer if name in used)
        try:
            placed = place([Network("random", blocks, tuple(links))], LOOK)[0]
        except FigureError as refusal:
            assert "touch" in str(refusal) or "runs through" in str(refusal)  # noqa: PT017 - arrows may be refused, never an overlap
            continue
        rects = [placed.rects[b.name] for b in blocks]
        assert not any(a.meets(b) for a, b in itertools.combinations(rects, 2))


def test_a_longer_word_moves_the_neighbour() -> None:
    def gap(words: str) -> float:
        network = Network("pair", (box("top"), box("a", words), box("b")), (Link("top", "a"), Link("top", "b")))
        x = place([network], LOOK)[0].x
        return x["b"] - x["a"]

    assert gap("a much longer label") > gap("a") + 0.3


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda n: dataclasses.replace(n, links=(*n.links, Link("input", "p", Kind.WEIGHTS))), "weights input to p pass over a row"),
        (lambda n: dataclasses.replace(n, links=(*n.links, Link("result", "input"))), "no row fits"),
        (lambda n: dataclasses.replace(n, blocks=(*n.blocks, box("lonely"))), "no link reaches 'lonely'"),
        (lambda n: dataclasses.replace(n, links=(*n.links, Link("p", "nowhere"))), "names 'nowhere', which is no block or frame here"),
        (lambda n: dataclasses.replace(n, frames=(Frame("all", ("p", "s")),)), "m stands inside the frame all"),
        (lambda n: dataclasses.replace(n, blocks=(*n.blocks, box("m"))), "'m' names two things"),
        (lambda n: dataclasses.replace(n, frames=(*n.frames, Frame("m", ("p",)))), "'m' names two things"),
        (lambda n: dataclasses.replace(n, frames=(*n.frames, Frame("empty", ()))), "'empty' holds nothing"),
        (lambda n: dataclasses.replace(n, frames=(*n.frames, Frame("other", ("s", "result")))), "share only a part"),
        (lambda n: dataclasses.replace(n, links=(*n.links, Link("p", "all"))), "starts inside its own end"),
        (lambda n: dataclasses.replace(n, links=(*n.links, Link("layer", "s", Kind.WEIGHTS))), "weights, which join two layers of circles"),
        (lambda n: dataclasses.replace(n, links=(*n.links, Link("layer", "all", Kind.WEIGHTS))), "weights, which join two layers of circles"),
        (lambda _: Block("nothing", Shape.CIRCLE), "'nothing' needs either its numbers"),
        (lambda _: numbers_and_count(), "'both' needs either its numbers"),
        (lambda _: Block("bare", Shape.BOX), "'bare' holds words"),
    ],
)
def test_what_a_reader_would_trip_over_is_refused(change, named: str) -> None:
    with pytest.raises(FigureError) as refusal:
        place([change(branches())], LOOK)
    assert named in str(refusal.value)


def test_networks_wider_than_the_page_are_refused_by_name() -> None:
    with pytest.raises(FigureError, match=r"wider than the page together \('branches' \d"):
        draw([branches()] * 3, "three", LOOK)


def test_a_drawn_network_shows_every_number_and_a_short_layer_as_dots() -> None:
    fig = draw([branches()], "one", LOOK)
    ax = fig.axes[0]
    assert {"0.2", "0.5", "1.5", "2.2", "one", "branches", "result"} <= {t.get_text() for t in ax.texts}
    circles = [p for p in ax.patches if type(p).__name__ == "Circle"]
    assert len(circles) == 1 + (LOOK.nodes_drawn - 1) + 3 + 6  # input, layer without its middle, the three dots, the numbers
    plt.close(fig)


def test_a_frame_holds_its_blocks_with_a_margin() -> None:
    placed = place([branches()], LOOK)[0]
    inner = Rect.around(placed.rects[n] for n in ("p", "m", "s"))
    assert placed.rects["all"] == inner.grown(LOOK.frame_in)


def test_an_arrow_that_skips_rows_goes_round_and_leaves_the_rest_in_place() -> None:
    plain = place([branches()], LOOK)[0]
    link = Link("input", "result")
    placed = place([dataclasses.replace(branches(), links=(*branches().links, link))], LOOK)[0]
    assert placed.round_ == (link,)
    assert placed.blocked(link) == []
    assert placed.paths(link)[0][1:-1, 0].min() > placed.rects["all"].right
    assert {n: placed.x[n] - placed.x["layer"] for n in plain.x} == pytest.approx({n: x - plain.x["layer"] for n, x in plain.x.items()}, abs=1e-2)


def test_arrows_that_would_cross_are_refused_and_the_other_order_is_drawn() -> None:
    links = (Link("a", "d"), Link("b", "c"))
    with pytest.raises(FigureError, match="a to d and b to c touch"):
        place([Network("crossed", tuple(map(box, "abcd")), links)], LOOK)
    place([Network("straight", tuple(map(box, "abdc")), links)], LOOK)


def test_several_networks_that_feed_one_result_stay_straight_above_it() -> None:
    names = "uvw"
    blocks = (*(Block(f"{n}{i}", Shape.CIRCLE, count=3) for n in names for i in range(3)), box("average"))
    links = [Link(f"{n}{i}", f"{n}{i + 1}", Kind.WEIGHTS) for n in names for i in range(2)] + [Link(n, "average") for n in names]
    x = place([Network("ensemble", blocks, tuple(links), tuple(Frame(n, tuple(f"{n}{i}" for i in range(3))) for n in names))], LOOK)[0].x
    for n in names:
        assert x[f"{n}0"] == pytest.approx(x[f"{n}2"], abs=1e-2)
    assert x["average"] == pytest.approx(x["v2"], abs=1e-2)


def test_the_same_blocks_in_opposite_order_in_two_networks_are_refused() -> None:
    one, other = (Network(t, (box("a"), box("b")), (link,)) for t, link in (("one", Link("a", "b")), ("other", Link("b", "a"))))
    with pytest.raises(FigureError, match="opposite order"):
        rows_of([one, other])


def test_numbers_that_come_from_numbers_get_an_arrow_each_and_boxes_of_a_row_are_equally_high() -> None:
    links = (*branches().links, Link("all", "other"))
    other = Block("other", Shape.BOX, words=(Words("first line"), Words("second line")))
    placed = place([dataclasses.replace(branches(), blocks=(*branches().blocks, other), links=links)], LOOK)[0]
    arrows = placed.paths(next(link for link in links if link.end == "s"))
    assert [a[0, 0] for a in arrows] == pytest.approx([x for x, _ in placed.spots("m")])
    assert [a[-1, 0] for a in arrows] == pytest.approx([x for x, _ in placed.spots("s")], abs=1e-3)
    one, two = placed.rects["result"], placed.rects["other"]
    assert (one.top, one.bottom) == (two.top, two.bottom)


def test_no_network_is_refused() -> None:
    with pytest.raises(FigureError, match="no network to draw"):
        draw([], "none", LOOK)
