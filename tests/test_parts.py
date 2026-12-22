"""The whole is calculated from its parts by the law of total variance, and the figure states it with both pieces of its variance."""

import math
import re
from decimal import Decimal

import matplotlib.pyplot as plt
import numpy as np
import pytest

from study_figures.checks import FigureError, check
from study_figures.look import Look
from study_figures.network import Words
from study_figures.parts import Part, Whole, Wording, draw

LOOK = Look.load()


def whole(title: str, deviations: tuple[float, ...], source: tuple[str, ...] = ("two lines on", "where it comes from")) -> Whole:
    values, weights = (4.6, 14.0, 26.2), (0.03, 0.56, 0.41)
    return Whole(title, tuple(Part(f"class {i + 1}", *numbers, LOOK.series[i]) for i, numbers in enumerate(zip(values, deviations, weights, strict=True))), source)


def test_the_whole_is_that_of_draws_from_the_parts() -> None:
    one = whole("one", (2.8, 2.8, 5.4))
    rng = np.random.default_rng(1)
    chosen = rng.choice(3, 400_000, p=one.shares)
    drawn = rng.normal(np.array([p.value for p in one.parts])[chosen], np.array([p.deviation for p in one.parts])[chosen])
    assert one.value == pytest.approx(drawn.mean(), abs=0.05)
    assert one.deviation == pytest.approx(drawn.std(), rel=0.01)


def test_the_figure_passes_the_checks_names_each_part_once_and_states_every_number() -> None:
    wholes = [whole("one", (2.8, 2.8, 5.4)), whole("other", (1.5, 2.6, 3.4)), whole("True", (1.4, 2.5, 3.0))]
    fig = draw(wholes, "a title", LOOK, Wording("y", parts="three classes:"), foot=[Words("a line")])
    check(fig, LOOK)
    said = [(t.get_text(), t.get_color()) for t in fig.texts]
    assert [t for t in said if t[0].startswith("class")] == [(f"class {i + 1}", LOOK.series[i]) for i in range(3)]
    for w in wholes:
        assert {(f"{p.value:.1f} ± {p.deviation:.1f}", p.colour) for p in w.parts} | {(f"{w.value:.1f} ± {w.deviation:.1f}", LOOK.ink)} <= set(said)
    assert len({ax.get_xlim() for ax in fig.axes if ax.lines}) == 1
    plt.close(fig)


def test_what_is_printed_adds_up_for_a_reader() -> None:
    awkward = Whole("6.23 + 14.93 = 21.16", (Part("low", 0.0, math.sqrt(6.23), 0.5, LOOK.ink), Part("high", 2 * math.sqrt(14.93), math.sqrt(6.23), 0.5, LOOK.ink)))
    small = Whole("0.04 + 0.05", (Part("low", 0.0, 0.2, 0.5, LOOK.ink), Part("high", 2 * math.sqrt(0.05), 0.2, 0.5, LOOK.ink)))
    for wholes in ([awkward], [small], [awkward, small]):
        fig = draw(wholes, "a title", LOOK, Wording("y"))
        laws = [[t.get_text() for t in ax.texts] for ax in fig.axes if ax.texts]
        plt.close(fig)
        assert len(laws) == len(wholes)
        for law, root in laws:
            inside, between, total = re.fullmatch(r"([\d.]+) \+ ([\d.]+) = ([\d.]+)", law).groups()
            assert Decimal(inside) + Decimal(between) == Decimal(total)
            assert root == f"standard deviation $\\sqrt{{\\mathbf{{{total}}}}}$ = {math.sqrt(float(total)):.1f}"


def test_words_that_leave_no_room_for_the_marks_are_refused() -> None:
    with pytest.raises(FigureError, match="shorten 'about'"):
        draw([whole("one", (2.8, 2.8, 5.4), ("a very long line of words " * 5,))], "a title", LOOK, Wording("y"))


@pytest.mark.parametrize("change", [{"weight": 0.0}, {"weight": -1.0}, {"deviation": -1.0}])
def test_parts_that_make_no_whole_are_refused(change: dict[str, float]) -> None:
    part = {"name": "one", "value": 1.0, "deviation": 1.0, "weight": 1.0, "colour": LOOK.ink} | change
    with pytest.raises(FigureError, match="at least one part has weight"):
        Whole("none", (Part(**part),))
