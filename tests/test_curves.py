"""Each curve is named once in its colour and marked at the same input in every panel, and the panels of a row share one scale."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from study_figures.checks import FigureError, check
from study_figures.curves import Curve, Marked, Panel, Row, draw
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
    plt.close(fig)


def test_rows_with_different_numbers_of_panels_are_refused() -> None:
    with pytest.raises(FigureError, match="same number of panels"):
        draw(X, [Row("one", (panel("a"), panel("b"))), Row("other", (panel("a"),))], "a title", LOOK, "input x")
