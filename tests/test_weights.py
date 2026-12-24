"""Words, colours and dashes on the lines between nodes, the mark of what differs, the table of who trains what, and two networks that are drawn the same."""

import dataclasses
import itertools

import matplotlib.colors
import matplotlib.pyplot as plt
import pytest

from study_figures.architecture import draw, refuse_twins
from study_figures.checks import FigureError, check
from study_figures.look import Look
from study_figures.network import Block, Cell, Kind, Link, Network, Shape, Trained, Words
from study_figures.placing import _crosses, place

LOOK = Look.load()
BLUE, ORANGE = LOOK.series[:2]
W = Kind.WEIGHTS


def node(name: str, value: str, words: str = "") -> Block:
    return Block(name, Shape.CIRCLE, (Cell(value),), (Words(words),) if words else ())


def two_by_two(title: str = "two by two", **changed: object) -> Network:
    """Two nodes, two results, every line with words: the two diagonals cross."""
    links = (
        Link("one", "A", W, (Words("1.0"), Words("+ 0.5", BLUE)), colour=BLUE),
        Link("two", "A", W, "0", used=False),
        Link("one", "B", W, "1.2", colour=ORANGE),
        Link("two", "B", W, "0.5", colour=ORANGE),
    )
    blocks = (node("one", "2.0", "node 1"), node("two", "1.0", "node 2"), node("A", "3.0", "a row of A"), node("B", "2.5", "a row of B"))
    return dataclasses.replace(Network(title, blocks, links), **changed)


def with_link(network: Network, number: int, **changed: object) -> Network:
    links = tuple(dataclasses.replace(k, **changed) if i == number else k for i, k in enumerate(network.links))
    return dataclasses.replace(network, links=links)


def test_words_stand_on_their_own_line_and_meet_no_other_line_node_or_word() -> None:
    placed = place([two_by_two()], LOOK)[0]
    assert placed.labels is not None
    assert set(placed.labels) == set(placed.network.links)
    for link, rect in placed.labels.items():
        crossing = [other for other in placed.network.links for ends in placed.segments(other) if _crosses(placed._traced(other)[0], rect)]
        assert crossing == [link]
        assert not any(rect.meets(placed.rects[b.name]) for b in placed.network.blocks)
    assert not any(a.meets(b) for a, b in itertools.combinations(placed.labels.values(), 2))


def test_pieces_stand_beside_each_other_in_their_colours_and_the_figure_passes_the_check() -> None:
    fig = draw([two_by_two()], "words on lines", LOOK)
    texts = {t.get_text(): t for t in fig.axes[0].texts}
    common, own = texts["1.0"], texts["+ 0.5"]
    assert matplotlib.colors.to_hex(own.get_color()) == BLUE
    fig.set_dpi(LOOK.dpi)
    fig.canvas.draw()
    check(fig, LOOK)
    plt.close(fig)
    assert common.get_position()[1] == own.get_position()[1]


def test_stacked_pieces_stand_one_under_the_other_and_take_less_room_sideways() -> None:
    look = dataclasses.replace(LOOK, pieces_stacked=True)
    beside, stacked = (place([two_by_two()], each)[0].labels for each in (LOOK, look))
    assert beside is not None
    assert stacked is not None
    link = two_by_two().links[0]
    assert stacked[link].right - stacked[link].left < beside[link].right - beside[link].left
    fig = draw([two_by_two()], "words on lines", look)
    texts = {t.get_text(): t for t in fig.axes[0].texts}
    (x, y), (under_x, under_y) = texts["1.0"].get_position(), texts["+ 0.5"].get_position()
    fig.set_dpi(look.dpi)
    fig.canvas.draw()
    check(fig, look)
    plt.close(fig)
    assert x == under_x
    assert abs(under_y - y) > look.pad_in


def test_words_that_have_no_clean_place_are_refused() -> None:
    with pytest.raises(FigureError, match="no clean place for the words on the lines"):
        place([with_link(two_by_two(), 0, words="a sentence far too long to stand on a line between two nodes")], LOOK)


def test_words_on_weights_between_larger_layers_are_refused() -> None:
    blocks = (Block("in", Shape.CIRCLE, count=3), node("out", "1.0"))
    with pytest.raises(FigureError, match="give each node a block of its own"):
        Network("layers", blocks, (Link("in", "out", W, "1.5"),))


def test_a_mark_without_words_is_refused() -> None:
    with pytest.raises(FigureError, match="marked new but has no words"):
        with_link(two_by_two(), 0, words="", new=True)


def drawn_lines(network: Network) -> list[tuple[str, object]]:
    fig = draw([network], "lines", LOOK)
    lines = [(matplotlib.colors.to_hex(line.get_color()), line.get_linestyle()) for line in fig.axes[0].lines]
    plt.close(fig)
    return lines


def test_a_line_has_its_colour_and_one_that_is_not_used_is_pale_and_dashed() -> None:
    lines = drawn_lines(two_by_two())
    assert [colour for colour, _ in lines] == [BLUE, LOOK.unused, ORANGE, ORANGE]
    assert [style for _, style in lines] == ["-", "--", "-", "-"]


def test_arrows_take_colour_and_dashes_too() -> None:
    blocks = tuple(Block(n, Shape.BOX, words=(Words(n),)) for n in ("top", "left", "right"))
    network = Network("arrows", blocks, (Link("top", "left", colour=BLUE), Link("top", "right", used=False)))
    assert {colour for colour, _ in drawn_lines(network)} == {BLUE, LOOK.unused}


def grounds(network: Network) -> int:
    fig = draw([network], "marks", LOOK)
    boxes = [t.get_bbox_patch() for t in fig.axes[0].texts if t.get_bbox_patch()]  # words on a line stand on a box of their own
    found = sum(matplotlib.colors.to_hex(p.get_facecolor()) == LOOK.highlight for p in (*fig.axes[0].patches, *boxes))
    plt.close(fig)
    return found


def test_what_differs_has_a_ground_behind_its_words_or_block() -> None:
    plain = two_by_two()
    marked = dataclasses.replace(with_link(plain, 3, new=True), blocks=(plain.blocks[0], dataclasses.replace(plain.blocks[1], new=True), *plain.blocks[2:]))
    assert (grounds(plain), grounds(marked)) == (0, 2)


def trained(step: int) -> tuple[Trained, ...]:
    return (Trained(Words("node 1"), Words("all rows")), Trained(Words("node 2"), Words("rows of B"), step))


def table_texts(*networks: Network) -> list[str]:
    fig = draw(networks, "who trains what", LOOK)
    found = [t.get_text() for t in fig.axes[0].texts]
    plt.close(fig)
    return found


def test_the_table_under_a_network_names_steps_only_where_a_network_has_more_than_one() -> None:
    together = two_by_two("together", training=trained(1))
    texts = table_texts(together)
    assert {"Part", "learns from", "node 2", "rows of B"} <= set(texts)
    assert "step" not in texts
    both = table_texts(together, two_by_two("in steps", training=trained(2)))
    assert both.count("step") == 2  # a column in both tables, so that they can be compared


def test_tables_of_unequal_length_keep_the_figure_readable() -> None:
    long = two_by_two("long", training=(*trained(2), Trained(Words("the weights"), Words("rows of A"))))
    short = two_by_two("short", training=trained(1)[:1])
    fig = draw([short, long], "one height", LOOK, foot=(Words("small print under both tables, wide enough to reach across the whole page from the one table to the other one"),))
    fig.set_dpi(LOOK.dpi)
    check(fig, LOOK)  # the foot stands under the longer table
    plt.close(fig)


def test_a_step_before_the_first_is_refused() -> None:
    with pytest.raises(FigureError, match="count the steps from 1"):
        Trained(Words("node 1"), Words("all rows"), 0)


def renamed(network: Network) -> Network:
    """The same drawing under other block names, title, colours and footer, with a mark."""
    blocks = tuple(dataclasses.replace(b, name=b.name + "'", cells=tuple(dataclasses.replace(c, colour=ORANGE) for c in b.cells)) for b in network.blocks)
    links = tuple(dataclasses.replace(k, start=k.start + "'", end=k.end + "'", colour=BLUE, new=bool(k.words)) for k in network.links)
    return Network("another title", blocks, links, footer=(Words("another footer"),), training=network.training)


def test_networks_that_differ_only_in_colours_titles_names_or_footer_are_refused() -> None:
    plain = two_by_two(training=trained(1))
    with pytest.raises(FigureError, match="'two by two' and 'another title'"):
        refuse_twins([plain, renamed(plain)], LOOK)
    with pytest.raises(FigureError, match="drawn the same"):
        draw([plain, renamed(plain)], "twins", LOOK)


@pytest.mark.parametrize(
    "change",
    [
        lambda n: with_link(n, 0, words="1.5"),
        lambda n: with_link(n, 1, used=True),
        lambda n: with_link(n, 0, strong=True),
        lambda n: dataclasses.replace(n, links=n.links[:3]),
        lambda n: dataclasses.replace(n, blocks=(node("one", "2.5", "node 1"), *n.blocks[1:])),
        lambda n: dataclasses.replace(n, blocks=(node("one", "2.0", "A's node"), *n.blocks[1:])),
        lambda n: dataclasses.replace(n, training=trained(2)),
    ],
)
def test_a_difference_a_reader_can_see_is_no_twin(change) -> None:
    plain = two_by_two(training=trained(1))
    refuse_twins([plain, dataclasses.replace(change(plain), title="other")], LOOK)


def test_a_line_through_the_words_beside_a_node_is_refused() -> None:
    tall = Block("one", Shape.CIRCLE, (Cell("2.0"),), tuple(Words("node 1") for _ in range(5)))
    network = two_by_two()
    with pytest.raises(FigureError, match="runs through the words beside one"):
        place([dataclasses.replace(network, blocks=(tall, *network.blocks[1:]))], dataclasses.replace(LOOK, labelled_in=0.8))


def test_pieces_on_an_arrow_stand_in_their_order_on_either_side_of_it() -> None:
    blocks = tuple(Block(n, Shape.BOX, words=(Words(n * 12),)) for n in ("t", "l", "r"))
    links = (Link("t", "l", words=(Words("aa"), Words("bb", BLUE))), Link("t", "r", words=(Words("cc"), Words("dd", BLUE))))
    fig = draw([Network("arrows", blocks, links)], "pieces", LOOK)
    check(fig, LOOK)
    at = {t.get_text(): t.get_window_extent() for t in fig.axes[0].texts}
    plt.close(fig)
    assert at["aa"].x1 < at["bb"].x0
    assert at["cc"].x1 < at["dd"].x0
