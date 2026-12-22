"""Measures words as they will be drawn, in inches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from matplotlib.figure import Figure

from study_figures.look import Look
from study_figures.network import Words

LINE_HEIGHT = 1.35  # of the font size, between two lines of words
AIR = 0.35  # of the font size, kept free between a high formula and its neighbours
POINTS = 72.0  # in an inch


@dataclass
class Ruler:
    """Measures words as they will be drawn."""

    look: Look
    figure: Figure = field(default_factory=Figure)

    def size(self, words: Words) -> float:
        """Its size in points."""
        return words.size or self.look.text_size

    def drawn(self, words: Words) -> tuple[float, float]:
        """Width and height of the ink."""
        text = self.figure.text(0, 0, words.text, fontsize=self.size(words), weight="bold" if words.bold else "normal")
        box = text.get_window_extent()
        text.remove()
        return float(box.width) / self.figure.dpi, float(box.height) / self.figure.dpi

    def width(self, words: Words) -> float:
        """How wide the ink is."""
        return self.drawn(words)[0]

    def height(self, words: Words) -> float:
        """The room a line takes: that of plain words, or more where a formula stands higher."""
        size = self.size(words) / POINTS
        return max(LINE_HEIGHT * size, self.drawn(words)[1] + AIR * size)

    def area(self, lines: Sequence[Words]) -> tuple[float, float]:
        """Width and height of lines under each other."""
        return max((self.width(w) for w in lines), default=0.0), sum(self.height(w) for w in lines)
