"""A figure with a fault is refused, the fault named, and nothing is written; a clean one leaves its picture, table and note."""

import dataclasses
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from study_figures.checks import FigureError, check, text_faults, words_on
from study_figures.look import Look
from study_figures.plotted import Kind, Plotted, Sketch, as_table, said_faults
from study_figures.save import save

LOOK = Look.load()
IDEA = Sketch("a made-up line")


def clean() -> Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, 1], [0, 1], color=LOOK.series[0])
    ax.set(xlabel="input", ylabel="output", title="a title")
    fig.tight_layout()
    return fig


@pytest.mark.parametrize(
    ("words", "place", "look", "named"),
    [
        (("best", "picked"), (0.5, 0.3), {}, "overlap: 'best' and 'picked'"),
        (("outside",), (0.99, 0.3), {}, "cut off at the image's edge: 'outside'"),
        (("touching",), (0.0, 0.5), {}, "cut off at the image's edge: 'touching'"),
        (("tiny",), (0.6, 0.3), {"fontsize": 5}, "5.0 points on the page, under 9.9: 'tiny'"),
        (("pale",), (0.6, 0.3), {"color": "#e8e8e8"}, "TEXT_CONTRAST"),
        (("struck",), (0.5, 0.5), {}, "TEXT_ON_LINE"),
    ],
)
def test_a_fault_is_refused_by_name(words, place, look, named: str) -> None:
    fig = clean()
    for word in words:
        if named == "TEXT_ON_LINE":
            fig.axes[0].text(*place, word, ha="center", va="center", **look)
        else:
            fig.text(*place, word, **look) if "color" not in look else fig.axes[0].text(*place, word, **look)
    with pytest.raises(FigureError) as refusal:
        check(fig, LOOK)
    assert named in str(refusal.value)
    plt.close(fig)


def test_a_wider_picture_counts_at_the_size_the_page_shows_it() -> None:
    fig = clean()
    assert text_faults(fig, 9.0, 8.0) == []
    assert any("under 9.0: 'a title'" in fault for fault in text_faults(fig, 9.0, 3.0))
    plt.close(fig)


def test_a_refused_figure_leaves_no_file_and_a_clean_one_all_three(tmp_path: Path) -> None:
    table = pd.DataFrame({"x": [0, 1]})
    bad = clean()
    bad.text(0.99, 0.5, "outside")
    with pytest.raises(FigureError):
        save(bad, tmp_path / "figure.png", "message", table, "note", LOOK, IDEA)
    assert list(tmp_path.iterdir()) == []
    save(clean(), tmp_path / "figure.png", "message", table, "note", LOOK, IDEA)
    assert {p.suffix for p in tmp_path.iterdir()} == {".png", ".csv", ".md"}
    plt.close("all")


def test_a_project_changes_only_what_it_names(tmp_path: Path) -> None:
    (own := tmp_path / "own.yaml").write_text("dpi: 90\n")
    assert Look.load(own).dpi == 90
    assert Look.load(own).ink == LOOK.ink
    own.write_text("")
    assert Look.load(own) == LOOK


@pytest.mark.parametrize(("settings", "named"), [("nodes_drawn: 4", "give an odd number"), ("nodes_drawn: 1", "3 or more"), ("colour: red", "sets ['colour'], which no look has")])
def test_a_setting_that_cannot_work_is_refused(tmp_path: Path, settings: str, named: str) -> None:
    (own := tmp_path / "own.yaml").write_text(settings)
    with pytest.raises(ValueError, match=re.escape(named)):
        Look.load(own)


def test_a_name_that_is_no_picture_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    with pytest.raises(FigureError, match="is no picture"):
        save(clean(), tmp_path / "figure.csv", "message", pd.DataFrame(), "note", LOOK, IDEA)
    assert list(tmp_path.iterdir()) == []


def test_the_check_measures_in_the_look_s_own_font() -> None:
    fig = clean()
    with LOOK.fonts():
        fig.text(0.5, 0.02, "$m$", ha="center")
    seen = []
    draws = fig.canvas.draw
    fig.canvas.draw = lambda *a, **k: (seen.append(plt.rcParams["mathtext.rm"]), draws(*a, **k))[1]
    check(fig, LOOK)
    assert set(seen) == {LOOK.font}
    plt.close(fig)


def test_words_are_measured_at_the_resolution_they_are_written_at() -> None:
    """A line that fits at matplotlib's own resolution and is cut off in the picture."""
    line = "A line of plain words that says nothing at all and is only here to be as wide as the page of a figure, up to its very last word"
    fig = plt.figure(figsize=(LOOK.page_width_in, 2.0), dpi=100)
    with LOOK.fonts():
        fig.text(0.018, 0.5, line, fontsize=11.0)
    with pytest.raises(FigureError, match="cut off at the image's edge"):
        check(fig, LOOK)
    plt.close(fig)


@pytest.mark.parametrize(
    ("places", "drawn", "refused"),
    [
        ([0, 50, 60, 70, 80, 90, 100], {}, True),
        ([0, 50, 60, 70, 80, 90, 100], {"marker": "o"}, False),
        (range(101), {}, False),
    ],
)
def test_a_line_over_a_gap_in_the_values_is_refused_unless_they_are_marked(places, drawn, refused: bool) -> None:
    fig = clean()
    fig.axes[0].clear()
    fig.axes[0].plot(list(places), [min(place, 50) for place in places], **drawn)
    fig.axes[0].set(xlabel="input", ylabel="output")
    if refused:
        with pytest.raises(FigureError, match="no value between 0 and 50"):
            check(fig, LOOK)
    else:
        check(fig, LOOK)
    plt.close(fig)


@pytest.mark.parametrize(("places", "refused"), [(range(201), True), (range(0, 201, 20), False), ([*range(0, 200, 2)][::-1], False)])
def test_dots_that_run_into_a_band_are_refused(places, refused: bool) -> None:
    """A dense curve is refused; dots that stand apart, and a cloud (its rows in no order along the panel), are not."""
    fig = clean()
    fig.axes[0].clear()
    fig.axes[0].plot(list(places), [place / 4 for place in places], "o", ms=3)
    fig.axes[0].set(xlabel="input", ylabel="output")
    if refused:
        with pytest.raises(FigureError, match="thick band"):
            check(fig, LOOK)
    else:
        check(fig, LOOK)
    plt.close(fig)


@pytest.mark.parametrize(
    ("dotted", "other_colour", "refused"),
    [((False, True), False, True), ((True, True), False, False), ((False, False), False, False), ((False, True), True, False)],
)
def test_a_curve_with_dots_in_one_panel_only_is_refused(dotted, other_colour: bool, refused: bool) -> None:
    """Three of ten panels had dots on the curve; a mark of another colour, as the best value, is another thing."""
    fig, axes = plt.subplots(1, 2, figsize=(6, 4), sharey=True)
    for ax, dots, name in zip(axes, dotted, ("one", "two"), strict=True):
        ax.plot(range(6), range(6), color=LOOK.series[0])
        if dots:
            ax.plot([1, 5], [1, 5], "o", color=LOOK.series[int(other_colour)], ms=3)
        ax.set(xlabel="input", ylabel="output", title=name)
    fig.tight_layout()
    if refused:
        with pytest.raises(FigureError, match="plain line in panel 'one' and has dots in panel 'two'"):
            check(fig, LOOK)
    else:
        check(fig, LOOK)
    plt.close(fig)


def test_the_links_of_a_drawing_are_no_curves() -> None:
    """A panel without its axis, as an architecture's: a long piece of a link was refused as a line over a gap."""
    fig = clean()
    fig.axes[0].clear()
    fig.axes[0].plot([0, 50, 51, 52, 53, 54], [0, 1, 1, 1, 1, 1])
    fig.axes[0].axis("off")
    check(fig, LOOK)
    plt.close(fig)


def test_a_step_outside_the_panel_is_no_gap() -> None:
    """A curve that leaves the panel and ends far below it draws no line there."""
    fig = clean()
    fig.axes[0].clear()
    fig.axes[0].plot(range(101), [*(50 - place for place in range(100)), -5000])
    fig.axes[0].set(xlabel="input", ylabel="output", ylim=(40, 100))
    check(fig, LOOK)
    plt.close(fig)


@pytest.mark.parametrize(("layer", "refused"), [(1, True), (-1, False)])
def test_a_box_over_a_picture_is_refused(layer: int, refused: bool) -> None:
    fig = clean()
    fig.axes[0].clear()
    fig.axes[0].imshow([[0, 1], [1, 0]])
    fig.axes[0].set(xlabel="input", ylabel="output")
    fig.add_artist(Rectangle((0, 0), 1, 1, facecolor="#dddddd", zorder=layer))
    if refused:
        with pytest.raises(FigureError, match="a box covers the picture"):
            check(fig, LOOK)
    else:
        check(fig, LOOK)
    plt.close(fig)


SAID = Plotted("CRPS, %", "ring with short steps", "step 4")
GAIN = Plotted("Gain, %", "ring with short steps", "step 4", Kind.DERIVED, "100 x (1 - exp(-gain))")
FACE = "CRPS, %  Ring with\nshort steps, step 4"


@pytest.mark.parametrize(
    ("plotted", "face", "why", "named"),
    [
        ([SAID], FACE, "", None),
        (IDEA, "", "", None),
        ([], FACE, "", "nothing says what is plotted"),
        ([dataclasses.replace(SAID, step=" ")], FACE, "", "step not given"),
        ([dataclasses.replace(SAID, name="Spatial error, %")], FACE + " Spatial error, %", "", "no established metric's name"),
        ([dataclasses.replace(SAID, name="CRPS gain, %")], FACE + " CRPS gain, %", "", "no established metric's name"),
        ([SAID], FACE + "0", "", "does not say its step"),  # step 40
        ([dataclasses.replace(SAID, name="MSE")], FACE + " RMSE", "", "does not say its name"),
        ([SAID, dataclasses.replace(SAID, data="shallow water", step="step 8")], FACE + " shallow water step 8", "", "different steps beside each other"),
        ([GAIN], FACE + " Gain, %: 100 x (1 - exp(-gain))", "", None),
        ([GAIN], FACE + " Gain, %", "", "does not say its formula"),
        ([dataclasses.replace(SAID, step=None)], FACE, "", None),
        ([SAID, dataclasses.replace(SAID, name="SSR", step=None)], FACE + " SSR", "", None),
        ([SAID, dataclasses.replace(SAID, step="step 8")], FACE + " step 8", "", None),  # one quantity at two steps is a comparison
        ([dataclasses.replace(SAID, data="shallow water")], FACE, "", "does not say its data"),
        ([SAID, dataclasses.replace(SAID, name="SSR", step="step 8")], FACE + " SSR step 8", "trained to step 4", "different steps beside each other"),
        ([SAID, dataclasses.replace(SAID, name="SSR", step="step 8")], FACE + " SSR step 8: the first is trained to step 4", "trained to step 4", None),
    ],
)
def test_a_figure_that_does_not_say_what_it_plots_is_refused(plotted, face: str, why: str, named: str | None, tmp_path: Path) -> None:
    fig = clean()
    where = tmp_path / "figure.png"
    if named is None:
        save(fig, where, "message", pd.DataFrame(), "note", LOOK, plotted, steps_differ=why, caption=face)
        assert where.exists()
        return
    with pytest.raises(FigureError, match=re.escape(named)):
        save(fig, where, "message", pd.DataFrame(), "note", LOOK, plotted, steps_differ=why, caption=face)
    assert list(tmp_path.iterdir()) == []


def test_words_are_read_wherever_a_figure_has_them(tmp_path: Path) -> None:
    """No caption helps here: each word stands on the figure in another kind of place, and one that stands nowhere is missed."""
    fig = plt.figure(figsize=(8, 5))
    left, right = fig.subfigures(1, 2)
    left.suptitle("ring data")
    ax = left.subplots()
    ax.plot([0, 1], [0, 1], label="a line")
    ax.legend(title="CRPS")
    ax.secondary_xaxis("top").set_xlabel("step 4")
    grid = right.subplots()
    grid.axis("off")
    grid.table([["100 x a | b"]])
    said = [Plotted("CRPS", "ring data", "step 4"), Plotted("a line", "ring data", "step 4", Kind.DERIVED, "100 \N{MULTIPLICATION SIGN} a | b")]
    assert said_faults(words_on(fig), said, LOOK) == []
    assert len(said_faults(words_on(fig), [dataclasses.replace(said[0], data="nowhere")], LOOK)) == 1
    plt.close(fig)
    assert all(len(re.findall(r"(?<!\\)\|", row)) == 5 for row in as_table(said).splitlines())
    own = tmp_path / "look.yaml"
    own.write_text("metrics: [Dice score]\n")
    assert {"CRPS", "Dice score"} <= set(Look.load(own).metrics)
