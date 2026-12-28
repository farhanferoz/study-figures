"""What a figure plots, said so that a reader could calculate it: for each quantity the metric's name, its formula, the data and the step.

``save`` asks for it and refuses a figure whose face does not say it: a score read at another step in each panel, or under a name made up for it, looks
like any other until a reader asks.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from study_figures.look import Look


class Kind(StrEnum):
    """What a plotted number is, which decides what a reader needs to calculate it."""

    METRIC = "metric"  # an established metric itself: its name says how it is calculated
    DERIVED = "derived"  # calculated from metrics (a gain, a share, a difference from the best): its formula stands on the figure
    VALUE = "value"  # a value of the data or of a setting itself, with its unit


@dataclass(frozen=True)
class Plotted:
    """One plotted quantity. Every word given here stands on the figure, or in the caption that it never goes without."""

    name: str  # as the figure says it: "CRPS, % of std. deviation"
    data: str  # which system and which run, test set or rollout: "ring with short steps"
    step: str | None  # which step, lead or frames, or the label of an axis of steps; None: the data have no steps
    kind: Kind = Kind.METRIC
    formula: str = ""  # of a derived quantity: "100 x (1 - exp(-gain))"


@dataclass(frozen=True)
class Sketch:
    """A drawing of an idea or a worked example: no metric is plotted."""

    why: str


def _flat(text: str) -> str:
    """Text as compared: small letters, one space between words, every dash and minus the same, a times sign as x."""
    return re.sub(r"\s+", " ", re.sub("[\N{EN DASH}\N{EM DASH}\N{MINUS SIGN}\N{NON-BREAKING HYPHEN}]", "-", text).replace("\N{MULTIPLICATION SIGN}", "x")).strip().lower()


def _says(face: str, words: str) -> bool:
    """Whether the flattened ``face`` has these words as one phrase of whole words: "step 4" is not in "step 40", nor "MSE" in "RMSE"."""
    return re.search(rf"(?<!\w){re.escape(_flat(words))}(?!\w|\.\d)", face) is not None


def _is_metric(name: str, metrics: Sequence[str]) -> bool:
    """Whether a name is an established metric's own, with at most what it is of, a unit or a remark after it: "CRPS gain" is none."""
    return any(re.fullmatch(rf"{re.escape(_flat(metric))}s?( of .+)?(,.+| ?\(.+\))?", _flat(name)) for metric in metrics)


def said_faults(face: str, plotted: Sequence[Plotted] | Sketch, look: Look, steps_differ: str = "") -> list[str]:
    """Each thing a reader would miss to know, and to calculate, what is plotted.

    Args:
        face: every word on the figure, and its caption where it never goes without one.
        plotted: every quantity on an axis or in a column.
        look: names the established metrics (``metrics``).
        steps_differ: why the quantities are read at different steps, in words that stand on the figure.
    """
    if isinstance(plotted, Sketch):
        return [] if plotted.why.strip() else ["Sketch: say why no metric is plotted."]
    if not plotted:
        return ["nothing says what is plotted: give save() a Plotted(name, data, step) for each axis and column, or Sketch(why) for a drawing of an idea."]
    face, faults = _flat(face), []
    for one in plotted:
        if one.kind is Kind.METRIC and not _is_metric(one.name, look.metrics):
            faults.append(
                f"{one.name!r} is no established metric's name. Use the metric's own (the look file lists them under metrics, a project adds its own there), "
                "or give kind=Kind.DERIVED with formula= and write the formula on the figure, or Kind.VALUE for a value of the data itself."
            )
        said = {"name": one.name, "data": one.data} | ({} if one.step is None else {"step": one.step}) | ({"formula": one.formula} if one.kind is Kind.DERIVED else {})
        faults += [f"{one.name!r}: {part} not given." for part, words in said.items() if not words.strip()]
        faults += [
            f"{one.name!r}: the figure does not say its {part}. {words!r} must stand on it as one phrase, or in caption= where it never goes without one."
            for part, words in said.items()
            if words.strip() and not _says(face, words)
        ]
    read_at: dict[tuple[str, str], set[str]] = {}  # the steps of each quantity on each data: one at several steps is a comparison, several each at its own are not
    for one in plotted:
        if one.step is not None:
            read_at.setdefault((_flat(one.name), _flat(one.data)), set()).add(_flat(one.step))
    if len({frozenset(steps) for steps in read_at.values()}) > 1 and not (steps_differ.strip() and _says(face, steps_differ)):
        each = "; ".join(f"{name} on {data}: {', '.join(sorted(steps))}" for (name, data), steps in read_at.items())
        faults.append(f"quantities at different steps beside each other ({each}): read all at the same, or say on the figure why not (steps_differ).")
    return faults


def as_table(plotted: Sequence[Plotted] | Sketch) -> str:
    """The quantities as a table for the note beside the picture."""
    if isinstance(plotted, Sketch):
        return f"No metric is plotted: {plotted.why}"
    cells = ((one.name, one.formula or one.kind.value, one.data, one.step or "none") for one in plotted)
    rows = ("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in cells)
    return "\n".join(["| Quantity | How it is calculated | Data | Step |", "|---|---|---|---|", *rows])
