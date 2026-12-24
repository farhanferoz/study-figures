"""Each curve is named once in its colour and marked at the same input in every panel, and the panels of a row share one scale."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from study_figures import results
from study_figures.checks import FigureError, check
from study_figures.curves import Curve, Gap, Level, Mark, Marked, Panel, Row, Spread, draw, table
from study_figures.look import Look
from study_figures.network import Words

LOOK = Look.load()
X = np.linspace(0, 10, 101)


def panel(title: str, scale: float = 1.0) -> Panel:
    bumps = [scale * np.exp(-((X - centre) ** 2) / 8) for centre in (2.0, 5.0, 8.0)]
    return Panel(title, tuple(Curve(f"class {i + 1}", b, LOOK.series[i], exact=b * 1.05) for i, b in enumerate(bumps)))


def test_the_figure_passes_the_checks_and_names_each_curve_once_in_its_colour() -> None:
    fig = draw(X, [Row("probability", (panel("one"), panel("two")))], "a title", LOOK, "input x", Marked(6.0, "x = 6"))
    check(fig, LOOK)
    named = [(t.get_text(), t.get_color()) for t in fig.texts if t.get_text().startswith("class")]
    assert named == [(f"class {i + 1}", LOOK.series[i]) for i in range(3)]
    for ax in fig.axes:
        dots = [line.get_xydata()[0].tolist() for line in ax.lines if line.get_marker() == "o"]
        assert dots == [pytest.approx([6.0, np.exp(-((6 - c) ** 2) / 8)], abs=1e-3) for c in (2.0, 5.0, 8.0)]
    plt.close(fig)


def test_the_panels_of_a_row_share_one_scale() -> None:
    fig = draw(X, [Row("probability", (panel("one"), panel("three times as high", 3.0)))], "a title", LOOK, "input x")
    left, right = fig.axes
    assert left.get_ylim() == right.get_ylim()
    assert left.get_ylim()[1] > 3.0
    plt.close(fig)
    fig = draw(X, [Row("probability", (panel("one"), panel("three times as high", 3.0)), own_scales=True)], "a title", LOOK, "input x")
    left, right = fig.axes
    assert left.get_ylim()[1] < 1.2 < 3.0 < right.get_ylim()[1]
    plt.close(fig)
    short, long = (Curve("one", np.ones(2), LOOK.series[0], along=np.array([0.0, end])) for end in (1.0, 50.0))
    fig = draw(np.array([]), [Row("edge", (Panel("few", (short,)), Panel("many", (long,))), own_scales=True), Row("edge", (Panel("few", (short,)),) * 2)], "a title", LOOK, "move")
    assert [ax.get_xlim()[1] for ax in fig.axes] == [1.0, 50.0, 1.0, 1.0], "an axis along that is its own does not stretch another row's"
    check(fig, LOOK)
    plt.close(fig)


def test_rows_of_one_quantity_share_their_scale_when_asked() -> None:
    rows = [Row("off", (panel("one"),)), Row("off", (panel("three times as high", 3.0),)), Row("other", (panel("one"),))]
    for asked in (True, False):
        fig = draw(X, rows, "a title", LOOK, "input x", one_scale_up=asked)
        first, second, other = (ax.get_ylim() for ax in fig.axes)
        assert (first == second) is asked
        assert second[1] > 3.0 > 1.2 > other[1], "another quantity keeps its own"
        fig.canvas.draw()
        numbers = [[tick.get_text() for tick in ax.get_xticklabels()] for ax in fig.axes]
        assert any(numbers[0]), "a value is read off under every row, not only under the last"
        assert numbers[0] == numbers[1] == numbers[2]
        plt.close(fig)


def test_curves_at_their_own_places_against_a_level() -> None:
    few, more = np.array([0.0, 2.0, 7.0]), np.array([0.0, 3.0, 12.0])
    bands = [(values - 0.2, values + 0.2) for values in (few / 7, -more / 12)]
    one = Curve("up", few / 7, LOOK.series[0], band=bands[0], along=few, mark=Mark.DOTTED_LINE)
    other = Curve("down", -more / 12, LOOK.series[1], band=bands[1], along=more, mark=Mark.DOTTED_LINE)
    fig = draw(
        np.array([]),
        [Row("edge", (Panel("new rows", (one, other)), Panel("training rows", (one,))))],
        "a title",
        LOOK,
        "predicted move at least",
        level=Level(0.0, "no better"),
        band="range",
    )
    check(fig, LOOK)
    for ax in fig.axes:
        assert ax.get_xlim()[0] < 0.0 < 12.0 < ax.get_xlim()[1], "no dot at an end is cut"
        assert [line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == ":"] == [0.0]
    drawn = [line.get_xydata() for line in fig.axes[0].lines if line.get_marker() == "o"]
    np.testing.assert_allclose(drawn, [np.c_[few, few / 7], np.c_[more, -more / 12]])
    assert "no better" in [text.get_text() for text in fig.legends[0].get_texts()]
    plt.close(fig)


def test_one_range_of_several_curves_is_a_band_that_only_the_words_for_the_bands_name() -> None:
    low, high = np.full(3, -1.0), np.array([1.0, 2.0, 5.0])
    places, nothing = np.arange(3.0), np.full(3, np.nan)
    both = [Curve(name, high - 1.0, LOOK.series[i], along=places) for i, name in enumerate(("one", "two"))]
    whole = Curve("their ranges", nothing, LOOK.grey, band=(low, high), along=places, mark=Mark.RANGE)
    fig = draw(np.array([]), [Row("edge", (Panel("", (whole, *both)),))], "a title", LOOK, "rows kept", Marked(1.0, "here"), band="both ranges")
    check(fig, LOOK)
    (ax,) = fig.axes
    assert [text.get_text() for text in fig.texts] == ["a title", "one", "two"]
    assert ax.collections[0].get_datalim(ax.transData).intervaly.tolist() == [-1.0, 5.0]
    assert sum(line.get_marker() == "o" for line in ax.lines) == len(both), "no dot where there is no curve"
    plt.close(fig)


def test_single_rows_stand_above_the_curve_that_is_read_off_them() -> None:
    moves, happened = np.array([7.0, 1.0, 4.0]), np.array([5.0, -2.0, 6.0])
    cloud = Curve("kept", happened, LOOK.series[0], exact=moves, along=moves, mark=Mark.CLOUD)
    curve = Curve("edge", np.array([1.0, 2.0]), LOOK.series[1], band=(np.array([0.5, 1.0]), np.array([1.5, 3.0])), along=np.array([1.0, 5.0]))
    rows = [Row("what happened", (Panel("", (cloud,)),)), Row("edge", (Panel("", (curve,)),))]
    fig = draw(np.array([]), rows, "a title", LOOK, "predicted move", Marked(3.0, "the threshold"), band="95% range")
    check(fig, LOOK)
    above, below = fig.axes
    assert above.get_xlim() == below.get_xlim() == (1.0, 7.0)
    dots = [line.get_xydata().tolist() for line in above.lines if line.get_marker() == "o"]
    assert dots == [np.c_[moves, happened].tolist()], "the single rows, and no mark on them: they are no curve to read a value from"
    right = next(line for line in above.lines if line.get_linestyle() == "--")
    np.testing.assert_array_equal(right.get_xdata(), [1.0, 4.0, 7.0])
    assert {"95% range", "the threshold", "exact"} == {text.get_text() for text in fig.legends[0].get_texts()}
    plt.close(fig)
    written = table(np.array([]), rows, "predicted\nmove")
    assert written[["curve", "predicted move", "value", "exact"]].iloc[:3].to_numpy().tolist() == [["kept", m, h, m] for m, h in zip(moves, happened, strict=True)]
    assert written[["low", "high"]].iloc[3:].to_numpy().tolist() == [[0.5, 1.5], [1.0, 3.0]]
    assert written["low"].isna().tolist() == [True] * 3 + [False] * 2


def test_words_above_and_below_keep_clear_of_curves_that_reach_both_ends() -> None:
    wave = Curve("wave", np.cos(X), LOOK.series[0])  # at its highest in the upper left corner, near its lowest in the lower right one
    fig = draw(X, [Row("y", (Panel("words", (wave,), (Words("above"),), (Words("below"),)), Panel("none", (wave,))))], "a title", LOOK, "x")
    check(fig, LOOK)
    left, right = fig.axes
    assert left.get_ylim() == right.get_ylim()
    fig.canvas.draw()
    above, below = (next(t for t in left.texts if t.get_text() == words).get_window_extent() for words in ("above", "below"))
    top, bottom = (left.transData.transform((0.0, end))[1] for end in (1.0, -1.0))
    assert above.y0 > top > bottom > below.y1
    plt.close(fig)


def test_dots_at_named_places_are_whole_and_the_names_stand_for_the_numbers() -> None:
    dots = Curve("a data set", np.array([1.0, -2.0, 4.0]), LOOK.series[0], along=np.array([0.0, 1.0, 1.2]), mark=Mark.DOTS)
    fig = draw(np.array([]), [Row("y", (Panel("", (dots,)),))], "a title", LOOK, "noise", named={0.0: "little", 1.0: "much"})
    check(fig, LOOK)
    (ax,) = fig.axes
    assert ax.get_xlim()[0] < 0.0 < 1.2 < ax.get_xlim()[1]
    assert dict(zip(ax.get_xticks(), [t.get_text() for t in ax.get_xticklabels()], strict=True)) == {0.0: "little", 1.0: "much"}
    plt.close(fig)


def test_rows_with_different_numbers_of_panels_are_refused() -> None:
    with pytest.raises(FigureError, match="same number of panels"):
        draw(X, [Row("one", (panel("a"), panel("b"))), Row("other", (panel("a"),))], "a title", LOOK, "input x")


def test_curves_that_would_mislead_are_refused() -> None:
    long, short = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0])
    for part in ({"exact": short}, {"band": (short, long)}, {"band": (long, short)}, {"deviation": short}, {"along": short}):
        with pytest.raises(FigureError, match="curve 'a' has 3 values"):
            Curve("a", long, LOOK.series[0], **part)
    plain, banded = (Curve("a", long, LOOK.series[0], along=long, band=band) for band in (None, (long - 1, long + 1)))
    for curve, words in ((banded, ""), (plain, "95% range")):
        with pytest.raises(FigureError, match="bands need words"):
            draw(np.array([]), [Row("y", (Panel("", (curve,)),))], "a title", LOOK, "x", band=words)
    with pytest.raises(FigureError, match="no value at the marked 7"):
        draw(np.array([]), [Row("y", (Panel("", (plain,)),))], "a title", LOOK, "x", Marked(7.0, "here"))
    with pytest.raises(FigureError, match=r"\['none'\] have no curve"):
        draw(np.array([]), [Row("y", (Panel("some", (plain,)), Panel("none", ())))], "a title", LOOK, "x")
    plt.close("all")


def test_the_mark_stands_on_the_curve_whatever_the_order_of_its_places() -> None:
    curve = Curve("a", np.array([1.0, 5.0, 2.0]), LOOK.series[0], along=np.array([3.0, 1.0, 2.0]))
    fig = draw(np.array([]), [Row("y", (Panel("", (curve,)),))], "a title", LOOK, "x", Marked(1.5, "here"))
    (dot,) = [line.get_xydata()[0].tolist() for line in fig.axes[0].lines if line.get_marker() == "o"]
    assert dot == [1.5, 3.5]
    plt.close(fig)


def test_two_numbers_of_one_thing_stand_against_the_line_where_they_are_equal() -> None:
    stated, quiet, noisy = np.array([50.0, 80.0, 99.0]), np.array([61.0, 90.0, 99.9]), np.array([40.0, 69.0, 97.0])
    curves = tuple(Curve("one", v, LOOK.series[0], along=stated, mark=m, part=p) for v, m, p in ((quiet, Mark.LINE, "quiet"), (noisy, Mark.DOTTED_LINE, "noisy")))
    dots = (Curve("one", noisy, LOOK.series[0], along=stated - 20, mark=Mark.DOTS),)  # its places reach lower than any value
    rows = [Row("real", (Panel("a", curves, (Words("6.9"),), (Words("7.7"), Words("5.7"))), Panel("b", dots)))]
    fig = draw(np.array([]), rows, "a title", LOOK, "stated", diagonal="real = stated", foot=[Words("what the numbers are"), Words("and of which rows")])
    check(fig, LOOK)
    for ax in fig.axes:
        assert ax.get_xlim() == ax.get_ylim(), "a line at half a right angle is where both are equal only on one scale"
        assert ax.get_xlim()[0] < 30.0 < 99.9 < ax.get_xlim()[1], "a dot at the end is not cut"
        (line,) = [line for line in ax.lines if line.get_linestyle() == "--"]
        assert line.get_slope() == 1
        assert line.get_xy1() == (30.0, 30.0)
    assert [(line.get_marker(), line.get_linestyle()) for ax in fig.axes for line in ax.lines[:-1]] == [("", "-"), ("o", "-"), ("o", "None")]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["real = stated", "noisy", "quiet"]
    first, second, third = (next(t for t in fig.axes[0].texts if t.get_text() == words).get_window_extent() for words in ("6.9", "7.7", "5.7"))
    assert first.y0 > second.y0 > third.y0, "words are read downwards in either corner"
    assert first.x0 < second.x0
    plt.close(fig)
    assert table(np.array([]), rows, "stated")["part"].tolist()[:6] == ["quiet"] * 3 + ["noisy"] * 3
    for wrong, said in (({"mark": Mark.DOTS, "exact": stated}, "both dashed"), ({"mark": Mark.LINE, "part": "loud"}, "a mark of its own")):
        with pytest.raises(FigureError, match=said):
            draw(np.array([]), [Row("real", (Panel("a", (*curves, Curve("two", noisy, LOOK.ink, along=stated, **wrong))),))], "a title", LOOK, "stated", diagonal="equal")
    plt.close("all")


def test_a_gap_is_a_line_at_each_place_with_its_numbers_and_the_names_of_its_curves_clear_of_them() -> None:
    along = np.array([0.0, 0.05, 0.2, 1.0, 2.0])  # both curves bend towards their names in the middle of them
    high, low = (
        Curve("the baseline", np.array([5.0, 9.0, 4.0, 7.4, 10.0]), LOOK.ink, along=along),
        Curve("the model", np.array([3.0, 1.0, 3.0, 1.2, 2.6]), LOOK.series[0], along=along),
    )
    zero, edge = Curve("nothing gained", np.zeros(5), LOOK.ink, along=along), Curve("edge", high.values - low.values, LOOK.series[1], along=along)
    above = Panel("one", (high, low), gap=Gap(high, low, "edge {size:.1f}", LOOK.series[1], at=1.0, ends="{:.1f}"))
    below = Panel("one", (edge, zero), gap=Gap(edge, zero, "{size:.1f}", LOOK.series[1], at=1.0))
    fig = draw(np.array([]), [Row("error", (above,)), Row("edge", (below,))], "a title", LOOK, "rows kept")
    check(fig, LOOK)
    assert [text.get_text() for text in fig.texts] == ["a title"], "nothing is said a second time under the title"
    assert not fig.legends
    fig.canvas.draw()
    for ax, ends, said in ((fig.axes[0], (low, high), ["1.2", "7.4", "edge 6.2"]), (fig.axes[1], (zero, edge), ["6.2"])):
        (lines,) = ax.collections
        np.testing.assert_array_equal(lines.get_segments(), [[[x, a], [x, b]] for x, a, b in zip(along, ends[0].values, ends[1].values, strict=True)])
        assert len(set(lines.get_linewidths())) == 1, "one that is wider would mean something"
        assert ax.get_xlim()[0] < 0.0 < 2.0 < ax.get_xlim()[1], "no line stands on the frame"
        assert {text.get_text() for text in ax.texts} == {*said, ends[0].name, ends[1].name}
        frame = ax.get_window_extent()
        for line, curve, side in ((ax.lines[0], ends[1], 1), (ax.lines[1], ends[0], -1)):
            box = next(t for t in ax.texts if t.get_text() == curve.name).get_window_extent()
            points = ax.transData.transform(line.get_xydata())
            heights = np.interp(np.linspace(box.x0, box.x1, 50), points[:, 0], points[:, 1])
            assert (side * ((box.y0 if side > 0 else box.y1) - heights) > 0).all(), "no curve runs through its own name, and the name stands outside the gap"
            assert frame.y0 <= box.y0 < box.y1 <= frame.y1, "the names stand inside the panel"
    plt.close(fig)


def test_a_panel_can_say_what_its_own_axis_is() -> None:
    shown = replace(panel("one"), along="size of a move")
    fig = draw(X, [Row("outcome", (panel("two"), panel("three"))), Row("edge", (shown, panel("three")))], "a title", LOOK, "threshold")
    assert [ax.get_xlabel() for ax in fig.axes] == ["", "", "size of a move", "threshold"]
    plt.close(fig)
    fig = draw(X, [Row("outcome", (shown,)), Row("edge", (panel("three"),))], "a title", LOOK, "threshold")
    assert [ax.get_xlabel() for ax in fig.axes] == ["size of a move", "threshold"]
    assert all(tick.label1.get_visible() for tick in fig.axes[0].xaxis.get_major_ticks()), "an axis with words of its own has its numbers too"
    plt.close(fig)


def test_a_scale_that_grows_for_the_words_keeps_its_wider_numbers_on_the_page() -> None:
    curve = Curve("a", np.linspace(0.0, 9.0, 101), LOOK.ink)
    fig = draw(X, [Row("y", (Panel("", (curve,), (Words("above"),) * 2),))], "a title", LOOK, "x")
    (ax,) = fig.axes
    assert ax.get_ylim()[1] > 10.0 > ax.dataLim.y1 * 1.05, "the words bring in a number of two digits"
    check(fig, LOOK)
    plt.close(fig)


def test_single_rows_stand_as_dots_in_the_words_too() -> None:
    curves = (Curve("a", X, LOOK.ink, mark=Mark.CLOUD, part="rows"), Curve("a", X, LOOK.ink, part="law"))
    fig = draw(X, [Row("y", (Panel("", curves),))], "a title", LOOK, "x")
    assert {h.get_label(): (h.get_marker(), h.get_linestyle()) for h in fig.legends[0].legend_handles} == {"rows": ("o", "None"), "law": ("", "-")}
    plt.close(fig)


def test_a_gap_that_cannot_be_drawn_is_refused() -> None:
    here, there = np.array([0.0, 1.0]), np.array([0.0, 2.0])
    one, other = (Curve(name, np.ones(2), LOOK.ink, along=here) for name in ("one", "other"))
    with pytest.raises(FigureError, match="at different places"):
        Gap(one, Curve("far", np.ones(2), LOOK.ink, along=there), "gap", LOOK.ink, at=0.5)
    with pytest.raises(FigureError, match=r"values at \[0.0, 1.0\]"):
        Gap(one, other, "gap", LOOK.ink, at=0.5)


def test_small_print_that_nobody_reads_is_refused() -> None:
    lines = [Words("a line")] * (LOOK.foot_lines + 1)
    plt.close(draw(X, [Row("y", (panel("one"),))], "a title", LOOK, "x", foot=lines[1:]))
    with pytest.raises(FigureError, match="move the rest to the note"):
        draw(X, [Row("y", (panel("one"),))], "a title", LOOK, "x", foot=lines)
    with pytest.raises(FigureError, match="move the rest to the note"):
        draw(X, [Row("y", (panel("one"),))], "a title", LOOK, "x", foot=[Words("a\nline\nmore")])
    group = results.Group("g", (results.Entry("a", (results.Found(1.0, "1", None),), LOOK.ink),), right=(0.0,))
    with pytest.raises(FigureError, match="move the rest to the note"):
        results.draw([group], [results.Column("error")], "a title", LOOK, "right", foot=lines)


def test_a_range_is_named_in_the_colour_of_its_curves_and_in_grey_where_they_differ() -> None:
    ranged = [Curve(name, np.ones(101), colour, band=(np.zeros(101), np.full(101, 2.0))) for name, colour in (("a", LOOK.series[0]), ("b", LOOK.series[1]))]
    for shown, colour in ((ranged[:1], LOOK.series[0]), (ranged, LOOK.grey)):
        fig = draw(X, [Row("y", (Panel("one", tuple(shown)),))], "a title", LOOK, "input x", band="95% range")
        (patch,) = fig.legends[0].get_patches()
        assert to_hex(patch.get_facecolor()) == colour
        plt.close(fig)


def test_curves_named_where_they_run_stand_clear_of_every_line_and_of_each_other() -> None:
    rise, bars = np.linspace(0, 1, 11), np.full(11, 0.02)
    curves = (
        Curve("the upper of the two", rise + 0.5, LOOK.series[0], deviation=bars, mark=Mark.DOTTED_LINE),
        Curve("the lower of the two", rise, LOOK.series[1], deviation=bars, mark=Mark.DOTTED_LINE, dashed=True),
    )
    rows = [Row("error", (Panel("one", curves), Panel("two", curves)))]
    fig = draw(np.arange(11.0), rows, "a title", LOOK, "input x", level=Level(0.6, "a level"), names_beside=True, bars_at=np.arange(11.0))  # its own bars take no name's place
    check(fig, LOOK)
    assert not [t for t in fig.texts if "of the two" in t.get_text()], "named at the curves, not under the title as well"
    for ax in fig.axes:
        solid, dashed = (next(line for line in ax.lines if line.get_gid() == curve.name) for curve in curves)
        assert solid.get_linestyle() == "-"
        assert dashed.get_linestyle() == "--"
        for words, line in zip(ax.texts, (solid, dashed), strict=True):
            box, other = words.get_window_extent(), dashed if line is solid else solid
            middle = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
            far = [abs(np.interp(middle[0], *ax.transData.transform(of.get_xydata()).T) - middle[1]) for of in (line, other)]
            assert far[0] < far[1], "a name stands nearer to its own curve"
            assert words.get_color() == line.get_color()
    plt.close(fig)


def test_a_curve_without_room_for_its_name_is_refused() -> None:
    crowd = tuple(Curve(f"curve number {i} of a crowd", np.full(11, i / 40), LOOK.series[i % 4]) for i in range(24))
    with pytest.raises(FigureError, match="has no free place at its curve in the panel 'crowd'"):
        draw(np.arange(11.0), [Row("error", (Panel("crowd", crowd),))], "a title", LOOK, "input x", names_beside=True)


def test_error_bars_stand_where_they_are_asked_for() -> None:
    curve = Curve("one", np.arange(5.0), LOOK.series[0], deviation=np.full(5, 0.5), mark=Mark.DOTTED_LINE)
    rows = [Row("error", (Panel("", (curve,)),))]
    counts = []
    for places in ((), (0.0, 4.0)):
        fig = draw(np.arange(5.0), rows, "a title", LOOK, "input x", bars_at=places)
        counts.append([len(bars.get_segments()) for bars in fig.axes[0].collections])
        plt.close(fig)
    assert counts == [[0], [2]]


@pytest.mark.parametrize(("spread", "first", "middle"), [(Spread.EVEN, 0, 0.25), (Spread.ROOT, 0, 0.5), (Spread.LOG, 1, np.log(50) / np.log(200))])
def test_a_steep_start_can_be_spread_along_the_axis(spread: Spread, first: int, middle: float) -> None:
    """The place 50 of 200 stands where the spread puts it; a place that an axis cannot hold is refused."""
    places = np.arange(first, 201)
    row = Row("gain", (Panel("one", (Curve("model", 1 - np.exp(-places / 20), LOOK.series[0]),)),))
    fig = draw(places, [row], "a title", LOOK, "patterns", spread=spread)
    check(fig, LOOK)
    ax = fig.axes[0]
    assert ax.transAxes.inverted().transform(ax.transData.transform((50, 0)))[0] == pytest.approx(middle, abs=0.01)
    plt.close(fig)
    if spread is not Spread.EVEN:
        with pytest.raises(FigureError, match="has no place for"):
            draw(places - 1.0 - first, [row], "a title", LOOK, "patterns", spread=spread)
