# study-figures

Figures for research notes. A figure is **described, never placed by hand**: you say what there is and what it comes from, the library works out where it stands, checks that it can be read, and refuses it if it cannot.

| Module | What it draws or does |
|---|---|
| `architecture` | Networks side by side: layers of nodes, numbers, results, and what comes from what. The same thing is in the same row in every network |
| `curves` | Curves along one input, in panels on one scale, with the exact curves behind them and one input marked through all panels; the difference of two curves at each place, where that is the point; or two numbers for one thing (stated and real coverage, the errors of two methods) against the diagonal, where both are equal. `names_beside=True` names each curve where it runs, `dashed` gives a curve a second difference beside its colour. `spread` gives the axis along a square root or a logarithm, where an even one squeezes a steep start |
| `parts` | How a number follows from weighted parts, in four steps beside the truth: weights and values along an input, the law inside each part, and all together (law of total variance) |
| `results` | Results in rows, in groups: a bar with its number and its error, from the value that would be right (a perfect prediction, the true value, the share a range should hold). One more method can stand behind a group as a thin line |
| `checks` | Refuses a line drawn straight over a gap in the values, dots that run into a thick band, a curve with dots in some panels only, and words that overlap, are cut off, too small, too pale or run through by a line (our own reading of every word, and the checks of [dartwork-mpl](https://github.com/dartworklabs/dartwork-mpl)) |
| `save` | Writes the picture, a table of every plotted value and a note of how each is computed; a refused figure leaves no file |
| `plotted` | What each axis and column shows, given to `save`: the metric's established name, or the formula of a number derived from it, the data and the step. A figure that does not say them, or that reads different quantities at different steps without a word, is refused |
| `look` | Sizes, font and colours, one file (`look.yaml`); a project's own file changes only what it names |

## A network

```python
from pathlib import Path

import pandas as pd
from study_figures.architecture import draw
from study_figures.network import Block, Kind, Link, Network, Shape, Words, numbers
from study_figures.look import Look
from study_figures.plotted import Sketch
from study_figures.save import save

look = Look.load()
values = [0.2, 0.5, 0.3]
network = Network(
    "A classifier",
    blocks=(
        Block("input", Shape.CIRCLE, count=1, words=(Words("input x"),)),
        Block("hidden", Shape.CIRCLE, count=64, words=(Words("64 nodes"),)),
        numbers("p", Shape.CIRCLE, values, look.series[:3], (Words("probability of each class"),)),
        Block("answer", Shape.BOX, words=(Words("Most likely class", bold=True), Words("class 2"))),
    ),
    links=(Link("input", "hidden", Kind.WEIGHTS), Link("hidden", "p", Kind.WEIGHTS), Link("p", "answer")),
)
figure = draw([network], "A network gives the probability of each class", look)
save(figure, Path("classifier.png"), "The network gives a probability for each class.", pd.DataFrame({"class": [1, 2, 3], "p": values}), "Made-up numbers.", look, Sketch("an architecture"))
```

There is no argument for a position, a size or a row. If a figure is refused, the message names what is in the way and what to change in the description.

What the outlines mean: a circle is computed by the network, a square is a number that the network does not give, a box holds words. A pale ground lies under blocks that something goes into together, a bracket under blocks that are used together.

A small network can also show its numbers on its lines and who trains what:

| Field | What it does |
|---|---|
| `Link.words` | A string or a tuple of `Words`. On weights it stands on the line, between two blocks of one node each; the library finds the place or refuses. Pieces keep their own colours |
| `Link.colour`, `Link.used` | The colour of a line or an arrow; `used=False` draws it pale and dashed |
| `Link.new`, `Block.new` | A highlight behind the one thing in which a network differs from the one beside it |
| `Network.training` | A table under the network, one `Trained(part, rows, step)` a line. The step column appears where a network of the figure has more than one step |

Where two lines into one block leave no room for their words beside each other, the look's `pieces_stacked: true` stands the pieces of one line under each other.

`draw` refuses two networks that differ only in colours, titles, names of blocks or footers (`refuse_twins`, which can also be called over the figures of a whole note).

## A network and a second network that says how probable each pattern is

`study_figures.mixture` draws one form: the examples follow one of two patterns, a second network gives the probability of each, and the two predictions are averaged with these probabilities. The body is a `Network` with a block for the inputs, its layers and one block of one node for each prediction; every node is a circle with its colour. A coloured line is a weight, and its colour says whose; a grey arrow passes a value on. The key names these colours and adds the lines inside the second network. Every place stands in `mixture.yaml`.

```python
from study_figures.mixture import Gate, Mixture, draw

gate = Gate("Chooser", "#7b4cc2", ("chance of north", "chance of south"), ("× chance of north", "× chance of south"), ("the Chooser's", "chances"), "the same day")
key = (Words("common", SHARED), Words("north's own", NORTH), Words("south's own", SOUTH))
model = Mixture("A model of two kinds of day", "North and south days follow different rules.", body, gate, end, key=key)
save(draw(model, look), path, message, table, note, look, Sketch("an architecture"))
```

Lines carry words only between blocks of one node each, or from blocks whose words are said once: a layer whose nodes are joined one to one is described with a block for each node. With numbers on the lines every line and node has its number, `adds` holds what each prediction adds to the end, and `foot` says what a number on a line is; without them `key` names each colour of a weight. `draw` raises `FigureError` for what the form does not draw: another number of predictions than two, more than four nodes under each other, more than two ranks between the first nodes and the predictions, frames, a footer, squares or boxes, and words that find no clean place.

## Results

```python
from study_figures.network import Words
from study_figures.plotted import Plotted
from study_figures.results import Column, Entry, Found, Group, draw, table

groups = [
    Group("Little noise", (Entry("Method A", (Found(0.13, "0.13", 0.01),), look.grey), Entry("Method B", (Found(0.10, "0.10", 0.01),), look.series[3], bold=True)), right=(0.0,)),
    Group("Much noise", (Entry("Method A", (Found(0.49, "0.49", 0.02),), look.grey), Entry("Method B", (Found(0.56, "0.56", 0.02),), look.series[3], bold=True)), right=(0.0,)),
]
columns = [Column("RMSE")]
figure = draw(groups, columns, "Method B wins where there is little noise", look, right="perfect prediction", error="one standard error", foot=[Words("RMSE on made-up test rows. 0: a perfect prediction")])
save(figure, Path("error.png"), "Method B is better with little noise and worse with much.", table(groups, columns), "Made-up numbers.", look, [Plotted("RMSE", data="made-up test rows", step=None)])
```

The same form serves every comparison with something known, so a reader learns it once. Several columns stand side by side, each with its own axis, whose numbers stand under every group. Where every bar starts from 0, no line is drawn there, so `foot` says what 0 is. A method without a result has `None` in place of a `Found`, and `without` says why.

## Install

```bash
uv add "study-figures @ git+https://github.com/farhanferoz/study-figures@v0.5.0"
```

Python 3.12 or later. Tests: `pytest tests`.
