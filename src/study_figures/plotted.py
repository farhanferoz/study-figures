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
    """Text as compared: small letters, one space between words, every dash and minus the same."""
    return re.sub(r"\s+", " ", re.sub("[\N{EN DASH}\N{EM DASH}\N{MINUS SIGN}\N{NON-BREAKING HYPHEN}]", "-", text)).strip().lower()


def said_faults(face: str, plotted: Sequence[Plotted] | Sketch | None, look: Look, steps_differ: str = "") -> list[str]:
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
        if one.kind is Kind.METRIC and not any(re.search(rf"\b{re.escape(_flat(metric))}s?\b", _flat(one.name)) for metric in look.metrics):
            faults.append(f"{one.name!r} is no established metric's name: use the metric's own, or call it derived and write its formula on the figure.")
        said = {"name": one.name, "data": one.data} | ({} if one.step is None else {"step": one.step}) | ({"formula": one.formula} if one.kind is Kind.DERIVED else {})
        faults += [f"{one.name!r}: {part} not given." for part, words in said.items() if not words.strip()]
        faults += [f"{one.name!r}: the figure does not say its {part} ({words!r})." for part, words in said.items() if words.strip() and _flat(words) not in face]
    read_at: dict[str, set[str]] = {}  # the steps of each quantity: one quantity at several steps is a comparison, several each at its own are not
    for one in plotted:
        read_at.setdefault(_flat(one.name), set()).add(_flat(one.step or ""))
    if len({frozenset(steps) for steps in read_at.values()}) > 1 and not (steps_differ.strip() and _flat(steps_differ) in face):
        each = "; ".join(f"{name}: {', '.join(sorted(steps)) or 'no step'}" for name, steps in read_at.items())
        faults.append(f"different quantities at different steps beside each other ({each}): read all at the same, or say on the figure why not (steps_differ).")
    return faults


def as_table(plotted: Sequence[Plotted] | Sketch) -> str:
    """The quantities as a table for the note beside the picture."""
    if isinstance(plotted, Sketch):
        return f"No metric is plotted: {plotted.why}"
    rows = (f"| {one.name} | {one.formula or one.kind.value} | {one.data} | {one.step or 'none'} |" for one in plotted)
    return "\n".join(["| Quantity | How it is calculated | Data | Step |", "|---|---|---|---|", *rows])
