"""Every result stands in its own row, a bar from what would be right to its value, with its number beside it; the caller gives no place."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.container import ErrorbarContainer

from study_figures.checks import FigureError, check
from study_figures.look import Look
from study_figures.results import Column, Entry, Found, Group, draw, table

LOOK = Look.load()
ONE = {"right": "perfect", "error": "one standard error"}


def group(name: str, values: tuple[float, ...], right: float = 0.0, error: float | None = 0.02) -> Group:
    entries = tuple(Entry(f"method {i + 1}", (Found(v, f"{v:.2f}", error),), LOOK.series[i], bold=i == 0) for i, v in enumerate(values))
    return Group(name, entries, (right,), "a note")


def test_each_result_stands_at_its_value_joined_to_the_right_one_of_its_group() -> None:
    groups = [group("quiet", (0.10, 0.20)), group("noisy", (0.70, 0.60, 0.65), right=0.5)]
    fig = draw(groups, [Column("error")], "a title", LOOK, **ONE)
    check(fig, LOOK)
    ax = fig.axes[0]
    bars = [(bar.get_x(), bar.get_x() + bar.get_width(), bar.get_y() + bar.get_height() / 2) for bar in ax.patches]
    assert bars == [
        pytest.approx(found) for found in [(0, 0.10, 1), (0, 0.20, 2), (0.5, 0.70, 5.25), (0.5, 0.60, 6.25), (0.5, 0.65, 7.25)]
    ]  # the names of the groups stand at 0 and 4.25
    errors = [
        (*np.asarray(bar[2][0].get_segments()[0])[:, 0], bar[2][0].get_segments()[0][0][1])
        for bar in ax.containers
        if isinstance(bar, ErrorbarContainer) and bar[2][0].get_segments()
    ]
    assert errors == [pytest.approx((end - 0.02, end + 0.02, row)) for _, end, row in bars]
    assert not [line for line in ax.lines if line.get_marker() == "o"]
    (upper,) = ax.child_axes  # the axis under the first group; the panel's own stands under the last
    fig.canvas.draw()
    assert [tick.get_text() for tick in upper.get_xticklabels()] == [tick.get_text() for tick in ax.get_xticklabels()]
    name = next(t for t in fig.texts if t.get_text() == "noisy").get_window_extent()
    assert ax.transData.transform((0, 2.5))[1] > upper.get_xticklabels()[0].get_window_extent().y1 > upper.get_xticklabels()[0].get_window_extent().y0 > name.y1
    heights = {t.get_text(): t.get_position()[1] for t in fig.texts}
    assert heights["method 3"] == heights["0.65"]
    assert list(table(groups, [Column("error")])["value"]) == [0.10, 0.20, 0.70, 0.60, 0.65]
    plt.close(fig)


@pytest.mark.parametrize(("values", "right", "low", "high"), [((0.1, 0.6), 0.0, 0.0, 0.62), ((88.0, 94.0), 95.0, 87.98, 95.0), ((90.0, 97.0), 95.0, 89.98, 97.02)])
def test_the_right_value_and_every_bar_are_in_view(values: tuple[float, float], right: float, low: float, high: float) -> None:
    fig = draw([group("one", values, right)], [Column("share")], "a title", LOOK, **ONE)
    left, end = fig.axes[0].get_xlim()
    assert left <= low
    assert end >= high
    assert (left == right) == (right <= min(values))
    assert (end == right) == (right >= max(values))
    plt.close(fig)


@pytest.mark.parametrize(
    ("values", "rights", "marked"), [((0.1, 0.6), (0.0, 0.0), False), ((0.1, -0.6), (0.0, 0.0), True), ((0.7, 0.6), (0.0, 0.5), True), ((88.0, 94.0), (95.0, 95.0), True)]
)
def test_a_line_marks_what_is_right_unless_it_is_the_zero_all_bars_start_from(values: tuple[float, float], rights: tuple[float, float], marked: bool) -> None:
    fig = draw([group(f"group {i}", (value,), right) for i, (value, right) in enumerate(zip(values, rights, strict=True))], [Column("error")], "a title", LOOK, **ONE)
    dashed = [line for line in fig.axes[0].lines if len(line.get_xdata()) and line.get_linestyle() == "--"]
    assert (len(dashed) == len(rights)) == marked
    assert ("perfect" in [words.get_text() for words in fig.legends[0].get_texts()]) == marked
    plt.close(fig)


def test_two_columns_each_have_their_own_axis_and_numbers() -> None:
    entry = Entry("method", (Found(83.8, "83.8 ± 0.3", 0.3), Found(90.8, "90.8 ± 0.2", 0.2)), LOOK.series[0])
    fig = draw([Group("noisy", (entry,), (90.0, 95.0))], [Column("%", "90% range"), Column("%", "95% range")], "a title", LOOK, **ONE)
    check(fig, LOOK)
    first, second = fig.axes
    assert first.get_xlim()[1] == 90.0
    assert second.get_xlim()[1] == 95.0
    numbers = {t.get_text(): t.get_position() for t in fig.texts if "±" in t.get_text()}
    assert numbers["83.8 ± 0.3"][0] < first.get_position().x0 < first.get_position().x1 < numbers["90.8 ± 0.2"][0] < second.get_position().x0
    assert numbers["83.8 ± 0.3"][1] == numbers["90.8 ± 0.2"][1]
    assert [bar.get_x() + bar.get_width() for ax in (first, second) for bar in ax.patches] == pytest.approx([83.8, 90.8])
    plt.close(fig)


@pytest.mark.parametrize(
    ("groups", "error", "named"),
    [
        ([Group("empty", (), (0.0,))], "", "at least one entry"),
        ([Group("two", (Entry("a", (Found(1.0, "1"), Found(2.0, "2")), "k"),), (0.0,))], "", "one right value for each"),
        ([group("one", (0.1,))], "", "say in `error`"),
        ([Group("long", (Entry("a very long name " * 12, (Found(1.0, "1"),), "k"),), (0.0,))], "", "no room"),
    ],
)
def test_what_cannot_be_drawn_is_refused_by_name(groups: list[Group], error: str, named: str) -> None:
    with pytest.raises(FigureError, match=named):
        draw(groups, [Column("error")], "a title", LOOK, "perfect", error)


def test_columns_of_one_quantity_have_axes_of_one_length_and_others_do_not() -> None:
    def limits(quantities: tuple[str, str], values: tuple[float, float], right: tuple[float, float]) -> list[tuple[float, float]]:
        entry = Entry("method", tuple(Found(v, f"{v}") for v in values), LOOK.series[0])
        fig = draw([Group("one", (entry,), right)], [Column(q) for q in quantities], "a title", LOOK, "perfect")
        found = [ax.get_xlim() for ax in fig.axes]
        plt.close(fig)
        return found

    (low, high), (other_low, other_high) = limits(("size", "size"), (5.8, 2.6), (5.0, 1.0))
    assert high - low == pytest.approx(other_high - other_low)
    assert (low, other_low) == (5.0, 1.0)  # both start at what is right
    (low, high), (other_low, other_high) = limits(("%", "%"), (83.8, 93.2), (90.0, 95.0))
    assert high - low == pytest.approx(other_high - other_low)
    assert (high, other_high) == (90.0, 95.0)  # or end there
    (low, high), (other_low, other_high) = limits(("%", "%"), (83.8, 97.0), (90.0, 95.0))
    assert (90.0 - low, high - 90.0) == pytest.approx((95.0 - other_low, other_high - 95.0))  # what is right stands at the same place in both
    (low, high), (other_low, other_high) = limits(("size", "%"), (5.8, 2.6), (5.0, 1.0))
    assert other_high - other_low > (high - low) * 1.5


def test_a_value_is_a_dot_where_its_error_bar_is_longer_than_any_bar() -> None:
    fig = draw([group("near", (18.1, 17.7), right=18.0, error=4.8)], [Column("y")], "a title", LOOK, **ONE)
    check(fig, LOOK)
    dots = [tuple(line.get_xydata()[0]) for line in fig.axes[0].lines if line.get_marker() == "o" and len(line.get_xdata())]
    assert dots == [pytest.approx((18.1, 1)), pytest.approx((17.7, 2))]
    assert not fig.axes[0].patches, "a dot stands alone: a sliver of a bar beside it reads as something of its own"
    plt.close(fig)


def test_one_figure_has_dots_or_bars_not_both() -> None:
    near, far = Found(1.0, "1.0", 5.0), Found(9.0, "9.0", 5.0)  # an error longer than the bar, and a bar longer than the error
    fig = draw([Group("g", (Entry("a", (near, far), LOOK.series[0]), Entry("b", (near, far), LOOK.series[1])), (0.0, 0.0))], [Column("y"), Column("z")], "a title", LOOK, **ONE)
    assert [len(ax.patches) for ax in fig.axes] == [2, 2], "the words for the error bar are drawn once, for every column"
    plt.close(fig)


def test_a_missing_result_is_said_and_moves_nothing_else() -> None:
    full, gap = Found(0.4, "0.40 ± 0.02", 0.02), Found(0.2, "0.20")
    fig = draw(
        [Group("one", (Entry("a", (full, None), LOOK.series[0]), Entry("b", (gap, gap), LOOK.series[1])), (0.0, 0.0))],
        [Column("y", "low"), Column("y", "high")],
        "a title",
        LOOK,
        **ONE,
    )
    check(fig, LOOK)
    assert [len(ax.patches) for ax in fig.axes] == [2, 1]
    places = {t.get_text(): t.get_position()[1] for t in fig.texts}
    assert places["not run"] == places["a"]
    fig = draw(
        [Group("one", (Entry("a", (None, full), "k"), Entry("b", (None, gap), "k"), Entry("c", (gap, None), "k")), (0.0, 0.0))],
        [Column("y"), Column("z")],
        "t",
        LOOK,
        **ONE,
        without="none",
    )
    assert [t.get_text() for t in fig.texts].count("none") == 3, "in every column"
    groups = [Group("one", (Entry("a", (full, None), "k"),), (0.0, 0.0))]
    assert list(table(groups, [Column("y"), Column("z")])["value"]) == [0.4]
    with pytest.raises(FigureError, match="no method has a result"):
        draw(groups, [Column("y", "low"), Column("y", "high")], "a title", LOOK, **ONE)
    plt.close(fig)


@pytest.mark.parametrize(("value", "error"), [(np.nan, 0.1), (np.inf, None), (1.0, np.nan), (1.0, -0.1)])
def test_a_result_that_would_leave_its_row_empty_is_refused(value: float, error: float | None) -> None:
    with pytest.raises(FigureError, match="give finite numbers"):
        Found(value, "a number", error)


def with_guide(name: str, values: tuple[float, ...], guide: tuple[float | None, ...], right: float = 0.0) -> Group:
    return replace(group(name, values, right), guide=guide)


def test_a_guide_stands_behind_the_rows_of_its_group_and_in_view() -> None:
    groups, columns = [with_guide("quiet", (0.10, 0.20), (0.90,)), with_guide("noisy", (0.40, 0.30), (None,))], [Column("error", "a title\nof two lines")]
    fig = draw(groups, columns, "a title", LOOK, **ONE, guide="another method")
    check(fig, LOOK)
    ax = fig.axes[0]
    (line,) = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert list(line.get_xdata()) == [0.90, 0.90]
    assert list(line.get_ydata()) == [0.5, 2.5]  # its two rows, at 1 and 2
    assert line.get_zorder() < min(bar.get_zorder() for bar in ax.patches)
    assert ax.get_xlim()[1] > 0.90
    assert "another method" in [words.get_text() for words in fig.legends[0].get_texts()]
    assert list(table(groups, columns, "another method")["name"]) == ["method 1", "method 2", "another method", "method 1", "method 2"]
    assert set(table(groups, columns, "another method")["quantity"]) == {"a title of two lines error"}
    plt.close(fig)


@pytest.mark.parametrize(
    ("guide", "right", "name", "named"),
    [((0.3,), 0.0, "", "which method it is"), ((0.3, 0.4), 0.0, "another method", "2 values for 1 columns"), ((0.3,), 0.5, "another method", "a row of its own")],
)
def test_a_guide_that_would_not_be_understood_is_refused(guide: tuple[float, ...], right: float, name: str, named: str) -> None:
    before = plt.get_fignums()
    with pytest.raises(FigureError, match=named):
        draw([with_guide("one", (0.6, 0.7), guide, right)], [Column("error")], "a title", LOOK, **ONE, guide=name)
    assert plt.get_fignums() == before  # no unfinished figure stays open


def test_a_guide_is_refused_before_it_is_drawn_or_listed_without_a_value_or_a_name() -> None:
    with pytest.raises(FigureError, match="finite"):
        with_guide("one", (0.6, 0.7), (float("nan"),))
    with pytest.raises(FigureError, match="which method it is"):
        table([with_guide("one", (0.6, 0.7), (0.3,))], [Column("error")])
