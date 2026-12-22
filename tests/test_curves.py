"""Each curve is named once in its colour and marked at the same input in every panel, and the panels of a row share one scale."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from study_figures.checks import FigureError, check
from study_figures.curves import Curve, Level, Mark, Marked, Panel, Row, draw, table
from study_figures.look import Look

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
        assert ax.get_xlim() == (0.0, 12.0)
        assert [line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == ":"] == [0.0]
    drawn = [line.get_xydata() for line in fig.axes[0].lines if line.get_marker() == "o"]
    np.testing.assert_allclose(drawn, [np.c_[few, few / 7], np.c_[more, -more / 12]])
    assert "no better" in [text.get_text() for text in fig.legends[0].get_texts()]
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
