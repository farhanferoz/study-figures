"""Each curve is named once in its colour and marked at the same input in every panel, and the panels of a row share one scale."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from study_figures.checks import FigureError, check
from study_figures.curves import Curve, Level, Marked, Panel, Row, draw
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


def test_curves_at_their_own_places_against_a_level() -> None:
    few, more = np.array([0.0, 2.0, 7.0]), np.array([0.0, 3.0, 12.0])
    bands = [(values - 0.2, values + 0.2) for values in (few / 7, -more / 12)]
    one = Curve("up", few / 7, LOOK.series[0], band=bands[0], along=few, dotted=True)
    other = Curve("down", -more / 12, LOOK.series[1], band=bands[1], along=more, dotted=True)
    fig = draw(
        np.array([]), [Row("edge", (Panel("new rows", (one, other)), Panel("training rows", (one,))))], "a title", LOOK, "predicted move at least", level=Level(0.0, "no better")
    )
    check(fig, LOOK)
    for ax in fig.axes:
        assert ax.get_xlim() == (0.0, 12.0)
        assert [line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == ":"] == [0.0]
    drawn = [line.get_xydata() for line in fig.axes[0].lines if line.get_marker() == "o"]
    np.testing.assert_allclose(drawn, [np.c_[few, few / 7], np.c_[more, -more / 12]])
    assert "no better" in [text.get_text() for text in fig.legends[0].get_texts()]
    plt.close(fig)


def test_rows_with_different_numbers_of_panels_are_refused() -> None:
    with pytest.raises(FigureError, match="same number of panels"):
        draw(X, [Row("one", (panel("a"), panel("b"))), Row("other", (panel("a"),))], "a title", LOOK, "input x")
