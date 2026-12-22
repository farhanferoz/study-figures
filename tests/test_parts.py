"""A number follows from its parts by the law of total variance, and the figure shows every step of it: the weights, the laws, the marks and the two pieces of the variance."""

import math
import re
from decimal import Decimal

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from study_figures.checks import FigureError, check
from study_figures.curves import Curve, Marked, Panel
from study_figures.look import Look
from study_figures.network import Words
from study_figures.parts import Along, Part, Whole, Wording, draw

LOOK = Look.load()
EDGES, WEIGHTS, VALUES = (0.0, 9.0, 19.0, 40.0), (0.03, 0.56, 0.41), (4.6, 14.0, 26.2)
X = np.linspace(0, 10, 101)
STEPS = ("1. The weights", "2. The laws", "3. The values", "4. The variance")


def flat(low: float, high: float) -> np.ndarray:
    return np.array([[low, high], [1 / (high - low)] * 2])


def whole(title: str, deviations: tuple[float, ...]) -> Whole:
    numbers = zip(VALUES, deviations, WEIGHTS, strict=True)
    return Whole(
        title,
        tuple(Part(f"class {i + 1}", *found, LOOK.series[i], flat(*EDGES[i : i + 2])) for i, found in enumerate(numbers)),
        ("where the values come from",),
        ("where the laws come from", "in two lines"),
    )


def drawn(wholes: list[Whole], true: Whole, panels: int | None = None) -> Figure:
    weights = Panel("one", tuple(Curve(f"class {i + 1}", np.full_like(X, w), LOOK.series[i], exact=np.full_like(X, w)) for i, w in enumerate(WEIGHTS)))
    values = [Panel(w.title, tuple(Curve(p.name, np.full_like(X, p.value), p.colour, deviation=np.full_like(X, p.deviation)) for p in w.parts)) for w in wholes]
    along = Along(X, (weights,) * (panels or len(wholes)), tuple(values), "input x", Marked(6.0, "x = 6"), (2.0, 6.0))
    bell = np.linspace(0, 40, 200)
    law = np.stack([bell, np.exp(-(((bell - 18) / 4.6) ** 2) / 2) / 4.6 / math.sqrt(2 * math.pi)])
    return draw(wholes, true, law, along, "a title", LOOK, Wording("y", STEPS), foot=[Words("a line")])


def test_the_whole_is_that_of_draws_from_the_parts() -> None:
    one = whole("one", (2.8, 2.8, 5.4))
    rng = np.random.default_rng(1)
    chosen = rng.choice(3, 400_000, p=one.shares)
    found = rng.normal(np.array([p.value for p in one.parts])[chosen], np.array([p.deviation for p in one.parts])[chosen])
    assert one.value == pytest.approx(found.mean(), abs=0.05)
    assert one.deviation == pytest.approx(found.std(), rel=0.01)


def test_the_figure_passes_the_checks_and_shows_the_same_parts_in_every_step() -> None:
    wholes, true = [whole("one", (2.8, 2.8, 5.4)), whole("other", (1.5, 2.6, 3.4))], whole("True", (1.4, 2.5, 3.0))
    fig = drawn(wholes, true)
    check(fig, LOOK)
    assert [t.get_text() for t in fig.texts if t.get_text().startswith("class")] == ["class 1", "class 2", "class 3"]
    for i, one in enumerate(wholes):
        _, values, laws, together = fig.axes[4 * i : 4 * i + 4]
        assert laws.get_xlim() == together.get_xlim()
        assert laws.get_position().x0 == together.get_position().x0
        for part, bars, line in zip(one.parts, values.collections, laws.lines, strict=False):
            ends = np.array([segment[:, 1] for segment in bars.get_segments()])
            assert ends == pytest.approx(np.array([[part.value - part.deviation, part.value + part.deviation]] * 2))
            assert np.trapezoid(line.get_ydata(), line.get_xdata()) == pytest.approx(part.weight)
            assert line.get_color() == part.colour
        assert {(f"{p.value:.1f} ± {p.deviation:.1f}", p.colour) for p in one.parts} <= {(t.get_text(), t.get_color()) for t in laws.texts}
        rows = {(f"{w.value:.1f} ± {w.deviation:.1f}", colour) for w, colour in ((one, LOOK.ink), (true, LOOK.grey))}
        assert rows <= {(t.get_text(), t.get_color()) for t in together.texts}
    plt.close(fig)


def test_what_is_printed_adds_up_for_a_reader() -> None:
    def halves(inside: float, between: float) -> Whole:
        ends = (0.0, 2 * math.sqrt(between))
        return Whole("True", tuple(Part(f"part {i}", at, math.sqrt(inside), 0.5, LOOK.ink, flat(20.0 * i, 20.0 * i + 20)) for i, at in enumerate(ends)))

    awkward, small = halves(6.23, 14.93), halves(0.04, 0.05)
    for wholes, true in (([awkward], awkward), ([small], small), ([awkward], small)):
        fig = drawn(wholes, true)
        said = [t.get_text() for t in fig.axes[-1].texts if "sqrt" in t.get_text()]
        plt.close(fig)
        assert len(said) == len((wholes[-1], true))
        for law in said:
            inside, between, total, under, root = re.fullmatch(r"([\d.]+) inside \+ ([\d.]+) between = ([\d.]+),  \$\\sqrt\{([\d.]+)\}\$ = ([\d.]+)", law).groups()
            assert Decimal(inside) + Decimal(between) == Decimal(total) == Decimal(under)
            assert root == f"{math.sqrt(float(total)):.1f}"


def test_a_whole_without_its_panels_is_refused() -> None:
    one = whole("one", (2.8, 2.8, 5.4))
    with pytest.raises(FigureError, match="every whole needs its panels"):
        drawn([one, one], one, panels=1)


@pytest.mark.parametrize("change", [{"weight": 0.0}, {"weight": -1.0}, {"deviation": -1.0}])
def test_parts_that_make_no_whole_are_refused(change: dict[str, float]) -> None:
    part = {"name": "one", "value": 1.0, "deviation": 1.0, "weight": 1.0, "colour": LOOK.ink, "law": flat(0, 2)} | change
    with pytest.raises(FigureError, match="at least one part has weight"):
        Whole("none", (Part(**part),))
