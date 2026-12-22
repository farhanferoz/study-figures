"""The whole is calculated from its parts by the law of total variance, and the figure states it with both pieces of its variance."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from study_figures.checks import FigureError, check
from study_figures.look import Look
from study_figures.parts import Part, Whole, draw

LOOK = Look.load()


def whole(title: str, deviations: tuple[float, ...]) -> Whole:
    values, weights = (4.6, 14.0, 26.2), (0.03, 0.56, 0.41)
    return Whole(title, tuple(Part(f"class {i + 1}", *numbers, LOOK.series[i]) for i, numbers in enumerate(zip(values, deviations, weights, strict=True))))


def test_the_whole_is_that_of_draws_from_the_parts() -> None:
    one = whole("one", (2.8, 2.8, 5.4))
    rng = np.random.default_rng(1)
    chosen = rng.choice(3, 400_000, p=one.shares)
    drawn = rng.normal(np.array([p.value for p in one.parts])[chosen], np.array([p.deviation for p in one.parts])[chosen])
    assert one.value == pytest.approx(drawn.mean(), abs=0.05)
    assert one.deviation == pytest.approx(drawn.std(), rel=0.01)


def test_the_figure_passes_the_checks_and_states_the_law_with_its_numbers() -> None:
    one, other = whole("one", (2.8, 2.8, 5.4)), whole("other", (1.5, 2.6, 3.4))
    fig = draw([one, other], (18.0, 4.6), "a title", LOOK, "y", ("inside the classes", "between the classes"))
    check(fig, LOOK)
    said = [t.get_text().strip() for t in fig.axes[-1].texts]
    for w in (one, other):
        assert {f"{w.inside:.1f}", f"{w.between:.1f}", f"= {w.inside + w.between:.1f} = {w.deviation:.1f}²"} <= set(said)
    plt.close(fig)


@pytest.mark.parametrize("change", [{"weight": 0.0}, {"weight": -1.0}, {"deviation": -1.0}])
def test_parts_that_make_no_whole_are_refused(change: dict[str, float]) -> None:
    part = {"name": "one", "value": 1.0, "deviation": 1.0, "weight": 1.0, "colour": LOOK.ink} | change
    with pytest.raises(FigureError, match="at least one part has weight"):
        Whole("none", (Part(**part),))
