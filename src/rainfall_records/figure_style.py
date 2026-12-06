"""House style for report figures.

Every figure function imports this module, so all figures match. The palette is Okabe and Ito's colour-blind-safe
set. Sizes follow column widths of 88, 120 and 180 mm, and the 170 mm text width of a 10 pt A4 article with 2 cm
margins, at 300 dpi.

Example:
    with figure_style():
        figure, axes = matplotlib.pyplot.subplots(1, 2, figsize=figure_size("double", 0.45))
        ...
        add_panel_labels(axes)
        save_figure(figure, output_directory / "fig2_height_agreement")
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot
import numpy
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.rcsetup import cycler
from matplotlib.typing import RcKeyType

# Colour roles. A group keeps its role colour in every figure and table of a document.
COLORS: dict[str, str] = {
    "primary": "#0072B2",  # main group or condition
    "comparison": "#D55E00",  # second group, bias and limit lines
    "trend": "#E69F00",  # fitted and regression lines
    "reference": "#6D6E71",  # reference bands and secondary lines
    "positive": "#009E73",
    "negative": "#CC79A7",
    "light": "#56B4E9",
    "highlight": "#F0E442",
}

# Order for unordered categorical series.
PALETTE: list[str] = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]

# Ordered scale from negative to positive, for Likert and rating bars.
DIVERGING_5: list[str] = ["#D55E00", "#E69F00", "#BBBBBB", "#56B4E9", "#0072B2"]

TABLE_HEADER_FILL = "#EFEFEF"

MILLIMETRES_PER_INCH = 25.4
# "text_width" is the text width of the report: A4 (210 mm) less two margins of 20 mm.
WIDTH_MM: dict[str, float] = {"single": 88.0, "one_and_half": 120.0, "double": 180.0, "text_width": 170.0}
DPI = 300

# Font sizes in points at final print size.
FONT_SIZE: dict[str, float] = {
    "base": 9,
    "tick": 8,
    "axis_label": 9,
    "title": 10,
    "legend": 7,
    "annotation": 8,
    "panel_label": 11,
}

RC_PARAMS: dict[RcKeyType, Any] = {
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "figure.constrained_layout.use": True,  # Fits labels inside the figure, so the saved width stays the column width.
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,  # TrueType embedding keeps text editable in the PDF.
    "ps.fonttype": 42,
    "svg.fonttype": "path",  # Text becomes outlines, so the SVG needs no installed font.
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_SIZE["base"],
    "axes.titlesize": FONT_SIZE["title"],
    "axes.titleweight": "bold",
    "axes.titlepad": 6,
    "axes.labelsize": FONT_SIZE["axis_label"],
    "axes.labelweight": "bold",
    "xtick.labelsize": FONT_SIZE["tick"],
    "ytick.labelsize": FONT_SIZE["tick"],
    "legend.fontsize": FONT_SIZE["legend"],
    "text.color": "0.15",
    "axes.labelcolor": "0.15",
    "xtick.color": "0.15",
    "ytick.color": "0.15",
    "axes.facecolor": "white",
    "axes.edgecolor": "0.8",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "0.8",
    "grid.alpha": 0.4,
    "grid.linewidth": 0.8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.prop_cycle": cycler(color=PALETTE),
    "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round",
    "scatter.edgecolors": "none",
    "errorbar.capsize": 4,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#CCCCCC",
    "legend.markerscale": 0.8,
    "legend.loc": "upper left",
}

# Bar and survey charts: L-shaped black axes, value grid only.
RC_PARAMS_BAR: dict[RcKeyType, Any] = {
    "axes.edgecolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "legend.frameon": False,
}

# Scatter keyword arguments.
MARKER_SUBJECT: dict[str, Any] = {"marker": "o", "s": 25, "facecolors": "none", "linewidths": 1.0}
MARKER_IMAGE: dict[str, Any] = {"marker": "s", "s": 12, "alpha": 0.35, "edgecolors": "none"}

# Line keyword arguments.
LINE_IDENTITY: dict[str, Any] = {"color": "black", "linestyle": "-", "linewidth": 1.5, "zorder": 1}
LINE_ZERO: dict[str, Any] = {"color": "black", "linewidth": 1.0, "alpha": 0.6, "zorder": 1}
LINE_BAND_INNER: dict[str, Any] = {"color": COLORS["reference"], "linestyle": "--", "linewidth": 1.0, "alpha": 0.6}
LINE_BAND_OUTER: dict[str, Any] = {"color": COLORS["reference"], "linestyle": "-.", "linewidth": 1.0, "alpha": 0.6}
LINE_GROUP_MEAN: dict[str, Any] = {"linestyle": ":", "linewidth": 2.0, "alpha": 0.8, "zorder": 2}


@contextmanager
def figure_style(kind: str = "default") -> Iterator[None]:
    """Apply the house style on top of matplotlib defaults, then restore the caller's settings.

    Args:
        kind: "default" for scatter, agreement and error plots; "bar" for bar and survey charts.

    Raises:
        ValueError: If kind is neither "default" nor "bar".
    """
    if kind not in ("default", "bar"):
        raise ValueError(f"Unknown figure style kind {kind!r}; use 'default' or 'bar'.")
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(RC_PARAMS)
        if kind == "bar":
            matplotlib.rcParams.update(RC_PARAMS_BAR)
        yield


def figure_size(width: str = "double", aspect: float = 0.6) -> tuple[float, float]:
    """Return (width, height) in inches for a journal column width.

    Args:
        width: "single" (88 mm), "one_and_half" (120 mm), "double" (180 mm) or "text_width" (170 mm).
        aspect: Height divided by width.
    """
    width_inches = WIDTH_MM[width] / MILLIMETRES_PER_INCH
    return width_inches, width_inches * aspect


def add_panel_labels(axes: Iterable[Axes], labels: Iterable[str] | None = None) -> None:
    """Write bold (a), (b), ... outside the top-left corner of each axes."""
    axes_list = list(numpy.ravel(list(axes)))
    if labels is None:
        labels = [f"({chr(ord('a') + index)})" for index in range(len(axes_list))]
    for axis, label in zip(axes_list, labels, strict=True):
        axis.text(
            -0.12,
            1.02,
            label,
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=FONT_SIZE["panel_label"],
            fontweight="bold",
        )


def color_legend_text(legend: Legend, label_colors: dict[str, str]) -> None:
    """Colour each legend label containing a key of label_colors in that key's colour."""
    for text in legend.get_texts():
        for key, color in label_colors.items():
            if key in text.get_text():
                text.set_color(color)


def add_identity_and_bands(axis: Axes, limits: tuple[float, float], bands: tuple[float, float]) -> None:
    """Draw y = x and two proportional error bands, such as (0.02, 0.05) for 2% and 5%.

    Both axes get the same limits, so agreement plots are square in data units.
    """
    x_values = numpy.array(limits)
    axis.plot(x_values, x_values, label="0% Error", **LINE_IDENTITY)
    for fraction, line_spec in zip(bands, (LINE_BAND_INNER, LINE_BAND_OUTER), strict=True):
        axis.plot(x_values, x_values * (1 + fraction), label=f"±{fraction * 100:g}% Error", **line_spec)
        axis.plot(x_values, x_values * (1 - fraction), **line_spec)
    axis.set_xlim(limits)
    axis.set_ylim(limits)


def padded_limits(values: numpy.ndarray, fraction: float = 0.05) -> tuple[float, float]:
    """Return the minimum and maximum of values, widened by fraction of the range on each side."""
    low, high = float(numpy.min(values)), float(numpy.max(values))
    padding = (high - low) * fraction
    return low - padding, high + padding


def save_figure(figure: Figure, path_without_suffix: Path, formats: tuple[str, ...] = ("png", "pdf")) -> list[Path]:
    """Save a figure as PNG at 300 dpi plus vector formats, close it, and return the paths."""
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in formats:
        path = path_without_suffix.with_suffix(f".{suffix}")
        figure.savefig(path, dpi=DPI)
        paths.append(path)
    matplotlib.pyplot.close(figure)
    return paths
