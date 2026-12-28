"""How every figure looks: sizes, colours by role and the checker's settings, from ``look.yaml`` and a project's own file on top of it."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

import dartwork_mpl  # noqa: F401 - registers its fonts with matplotlib
import matplotlib as mpl
import yaml

DEFAULT_FILE = Path(__file__).with_name("look.yaml")
FEWEST_NODES = 3  # one on each side of the dots


@dataclass(frozen=True)
class Look:
    """The settings of ``look.yaml``, which says what each one is."""

    page_width_in: float
    dpi: int
    edge_in: float
    font: str
    title_size: float
    heading_size: float
    text_size: float
    smallest_text: float
    longest_gap_in: float
    gap_times_usual: float
    dots_touching: float
    foot_lines: int
    ink: str
    paper: str
    grey: str
    line: str
    ground: str
    training: str
    series: tuple[str, ...]
    not_refused: dict[str, str]
    metrics: tuple[str, ...]
    nodes_drawn: int
    node_in: float
    pad_in: float
    gap_in: float
    frame_in: float
    weights_in: float
    arrow_in: float
    weight_width: float
    strong_weight_width: float
    arrow_width: float
    strong_arrow_width: float
    arrow_head: float
    edge_width: float
    labelled_in: float
    coloured_width: float
    label_places: tuple[float, ...]
    piece_gap_in: float
    pieces_stacked: bool
    unused: str
    unused_dash: tuple[float, ...]
    highlight: str
    strip_in: float
    strip_columns_in: float
    panel_in: float
    curve_width: float
    exact_width: float
    dot_size: float
    name_places: tuple[float, ...]
    marked_width: float
    band_shade: float
    cloud_dot: float
    cloud_shade: float
    result_shade: float

    def __post_init__(self) -> None:
        """Refuses a number of drawn nodes that leaves no middle for the dots."""
        if self.nodes_drawn < FEWEST_NODES or self.nodes_drawn % 2 == 0:
            raise ValueError(f"nodes_drawn is {self.nodes_drawn}: give an odd number, {FEWEST_NODES} or more, so that the dots stand in the middle of a layer.")

    def colour(self, role: int | str) -> str:
        """The colour a settings file names: a place in the series, or a setting of the look such as ``grey``."""
        return self.series[role] if isinstance(role, int) else str(getattr(self, role))

    def fonts(self) -> AbstractContextManager[None]:
        """The figure's font, in words and in formulas, and the resolution it is written at, for as long as a figure is measured, drawn or written; other figures keep theirs."""
        return mpl.rc_context(
            {
                "figure.dpi": self.dpi,  # words are up to some percent wider or narrower at another one
                "font.family": self.font,
                "mathtext.fontset": "custom",
                "mathtext.rm": self.font,
                "mathtext.it": f"{self.font}:italic",
                "mathtext.bf": f"{self.font}:bold",
            }
        )

    @staticmethod
    def load(own: Path | None = None) -> Look:
        """The default look, with what the project's file ``own`` changes; its ``metrics`` are added to the default ones.

        Raises:
            ValueError: the file names a setting that there is not.
        """
        settings = yaml.safe_load(DEFAULT_FILE.read_text())
        if own is not None:
            changed = yaml.safe_load(own.read_text()) or {}
            if unknown := changed.keys() - settings.keys():
                raise ValueError(f"{own} sets {sorted(unknown)}, which no look has; the settings are {sorted(settings)}.")
            settings |= changed | {"metrics": [*settings["metrics"], *changed.get("metrics", [])]}
        return Look(**settings | {name: tuple(settings[name]) for name in ("series", "metrics", "label_places", "name_places", "unused_dash")})


def in_its_fonts[**P, R](draws: Callable[P, R]) -> Callable[P, R]:
    """Runs a function that has a parameter ``look`` in that look's fonts."""
    signature = inspect.signature(draws)

    @functools.wraps(draws)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        look: Look = signature.bind(*args, **kwargs).arguments["look"]
        with look.fonts():
            return draws(*args, **kwargs)

    return wrapped
