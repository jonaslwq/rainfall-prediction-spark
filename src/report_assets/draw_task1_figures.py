"""Task 1 figures: 7 figures, each saved as PDF and as PNG at 300 dpi, drawn at the 170 mm report text width.

Figures, each drawn from the Task 1 tables of one pattern-analysis run:
    task1_years: wet-slot share, rain per wet slot, station anomalies and equivalent annual total per year. Each
        panel has a line for all stations and one for the stations at least 75% complete in every year (years.csv).
    task1_month_by_year: heat maps of wet-slot share and rain per wet slot by year and month (month_by_year.csv).
    task1_daily_cycle: wet-slot share and rain per wet slot by hour of day, one line per monsoon season
        (daily_cycle_by_season.csv).
    task1_station_maps: 8 maps, wet-slot share and rain per wet slot (rows) in each monsoon season (columns). A dot
        is the station's value / the unweighted mean over the stations of that season, and each map writes that
        island mean (station_maps_by_season.csv, the 4 season rows of each station).
    task1_heavy_windows: station-days with a 30-minute window above 20 mm per 1,000 present station-days, by year
        and by calendar month, from sums over the table rows (windows_over_20mm.csv).
    task1_rain_events: the share of rain events by onset hour and the events per 100 present station-days by year.
        Two more panels give the events-weighted mean of the per-row median duration and peak by onset hour
        (rain_events.csv, with present_station_days of windows_over_20mm.csv).
    task1_exceedance: the share of complete 30-minute windows above each amount, on log scales, one line per season
        (exceedance_by_season.csv).

Style: the house style of figure_style (Okabe and Ito colours, bold axis labels with units, panel labels) and the
viridis colour map for heat maps. The station maps share one diverging scale (BrBG) centred at a ratio of 1, from
1 - h to 1 + h. The value h is the 98th percentile of |ratio - 1| over both measures, and dots beyond the scale take
the end colours. Each season has its own colour, marker and line style, so a grey print keeps the seasons apart.
Figures carry no title, because the caption in the report names the figure.
"""

from __future__ import annotations

import calendar
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot
import numpy
import pandas
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.ticker import MaxNLocator

from src.config import (
    DAILY_CYCLE_BY_SEASON_TABLE_FILE,
    EXCEEDANCE_BY_SEASON_TABLE_FILE,
    MONTH_BY_YEAR_TABLE_FILE,
    RAIN_EVENTS_TABLE_FILE,
    STATION_MAPS_BY_SEASON_TABLE_FILE,
    TASK1_DAILY_CYCLE_FIGURE_FILE,
    TASK1_EXCEEDANCE_FIGURE_FILE,
    TASK1_HEAVY_WINDOWS_FIGURE_FILE,
    TASK1_MONTH_BY_YEAR_FIGURE_FILE,
    TASK1_RAIN_EVENTS_FIGURE_FILE,
    TASK1_STATION_MAPS_FIGURE_FILE,
    TASK1_YEARS_FIGURE_FILE,
    WINDOWS_OVER_20MM_TABLE_FILE,
    YEARS_TABLE_FILE,
)
from src.rainfall_records.data_schemas import ALL_SEASONS
from src.rainfall_records.figure_style import (
    COLORS,
    PALETTE,
    add_panel_labels,
    figure_size,
    figure_style,
    save_figure,
)
from src.rainfall_records.slot_arithmetic import MONSOON_SEASON_BY_MONTH, MONSOON_SEASONS

logger = logging.getLogger(__name__)

COLOUR_MAP = "viridis"
# Heat map cells without a value: a light grey level.
MISSING_CELL_COLOUR = "0.88"
SEASON_LABELS = {
    "northeast": "Northeast (Dec to Mar)",
    "inter_monsoon_1": "Inter-monsoon 1 (Apr, May)",
    "southwest": "Southwest (Jun to Sep)",
    "inter_monsoon_2": "Inter-monsoon 2 (Oct, Nov)",
    ALL_SEASONS: "All seasons",
}
SEASON_STYLES: dict[str, dict[str, Any]] = {
    "northeast": {"color": PALETTE[0], "marker": "o", "linestyle": "-"},
    "inter_monsoon_1": {"color": PALETTE[1], "marker": "s", "linestyle": "--"},
    "southwest": {"color": PALETTE[2], "marker": "^", "linestyle": "-."},
    "inter_monsoon_2": {"color": PALETTE[3], "marker": "D", "linestyle": ":"},
}
PANEL_LABELS = {"all": "All stations", "complete_75": "Stations at least 75% complete in every year"}
PANEL_STYLES: dict[str, dict[str, Any]] = {
    "all": {"color": COLORS["primary"], "marker": "o", "linestyle": "-"},
    "complete_75": {"color": COLORS["comparison"], "marker": "s", "linestyle": "--"},
}
LINE_MARKER_SIZE = 3.5
# Equirectangular map scale: km per degree of latitude over km per degree of longitude.
MAP_ASPECT = 111.0 / 110.6
MAP_MARGIN_DEG = 0.01
STATION_MAP_COLOUR_MAP = "BrBG"
# Station maps: height over the 170 mm width, dot area in points squared, and the 2 ticks of each axis on the island.
STATION_MAP_ASPECT = 0.39
STATION_DOT_AREA = 9
STATION_MAP_LONGITUDE_TICKS = (103.7, 103.9)
STATION_MAP_LATITUDE_TICKS = (1.3, 1.4)
# Text sizes in points of the 8 small maps, at least 6 pt in print.
STATION_MAP_FONT_SIZE = {"tick": 7, "panel_label": 7, "mean": 6.5, "title": 7.5, "colour_bar": 7, "x_label": 8}
RATIO_RANGE_QUANTILE = 0.98
# Half width of the colour scale when every ratio is 1, because a diverging scale needs vmin < 1 < vmax.
FALLBACK_RATIO_HALF_WIDTH = 0.05
# Columns of the station maps: value column, row label, and the format of the island mean.
STATION_MAP_MEASURES = (
    ("wet_slot_share_percent", "How often it rains:\nwet-slot share", "{:.1f}%"),
    ("rain_per_wet_slot_mm", "How hard it rains:\nrain per wet slot", "{:.2f} mm"),
)
MONTH_LETTERS = [calendar.month_abbr[month][0] for month in range(1, 13)]
HOUR_TICKS = list(range(0, 24, 3))
EXCEEDANCE_AMOUNT_TICKS_MM = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]


def finish_hour_axis(axes: Axes, label: str) -> None:
    """Label an hour-of-day axis from 0 to 23 with a tick every 3 hours."""
    axes.set_xlabel(label)
    axes.set_xticks(HOUR_TICKS)
    axes.set_xlim(-0.5, 23.5)


def save(figure: Figure, output_directory: Path, pdf_file_name: str) -> list[Path]:
    """Save a figure as PNG and PDF under the PDF file name's stem and return both paths."""
    paths = save_figure(figure, output_directory / Path(pdf_file_name).stem)
    for path in paths:
        logger.info("wrote %s (%d bytes)", path, path.stat().st_size)
    return paths


def generate_years(tables: dict[str, pandas.DataFrame], output_directory: Path) -> list[Path]:
    """Draw the per-year measures of both station panels in 4 panels."""
    years = tables[YEARS_TABLE_FILE]
    figure, axes_grid = matplotlib.pyplot.subplots(2, 2, sharex=True, figsize=figure_size("text_width", 0.62))
    axes_list = list(axes_grid.flat)
    for panel, style in PANEL_STYLES.items():
        rows = years[years["panel"] == panel].sort_values("year")
        if rows.empty:
            continue
        line = {**style, "markersize": LINE_MARKER_SIZE}
        axes_list[0].plot(rows["year"], rows["wet_slot_share"] * 100, label=PANEL_LABELS[panel], **line)
        axes_list[1].plot(rows["year"], rows["rain_per_wet_slot_mm"], **line)
        axes_list[2].plot(rows["year"], rows["frequency_anomaly"], **{**line, "linestyle": "-"})
        axes_list[2].plot(rows["year"], rows["intensity_anomaly"], **{**line, "linestyle": ":", "marker": "x"})
        axes_list[3].plot(rows["year"], rows["equivalent_annual_total_mm"], **line)
    axes_list[2].axhline(1.0, color=COLORS["reference"], linewidth=0.8)
    axes_list[2].plot([], [], color=COLORS["reference"], linestyle="-", marker="o", label="Frequency anomaly")
    axes_list[2].plot([], [], color=COLORS["reference"], linestyle=":", marker="x", label="Intensity anomaly")
    axes_list[2].legend(loc="best")
    axes_list[0].set_ylabel("Wet-Slot Share (%)")
    axes_list[1].set_ylabel("Rain per Wet Slot (mm)")
    axes_list[2].set_ylabel("Station Anomaly (ratio)")
    axes_list[3].set_ylabel("Annual Total (mm)")
    for axes in axes_list[2:]:
        axes.set_xlabel("Year")
    axes_list[0].set_xticks(sorted(int(year) for year in years["year"].unique()))
    handles, labels = axes_list[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2)
    add_panel_labels(axes_list)
    return save(figure, output_directory, TASK1_YEARS_FIGURE_FILE)


def year_month_grid(table: pandas.DataFrame, column: str) -> tuple[numpy.ndarray, list[int]]:
    """Return a year by month array of a column, NaN for a missing cell, and the years of its rows."""
    grid = table.pivot_table(index="year", columns="month", values=column, aggfunc="first", dropna=False)
    grid = grid.reindex(columns=range(1, 13))
    return grid.to_numpy(dtype=float), [int(year) for year in grid.index]


def draw_heat_map(figure: Figure, axes: Axes, values: numpy.ndarray, years: list[int], colour_label: str) -> None:
    """Draw one year by month heat map with its colour bar, with missing cells in light grey."""
    colour_map = matplotlib.colormaps[COLOUR_MAP].with_extremes(bad=MISSING_CELL_COLOUR)
    image = axes.imshow(numpy.ma.masked_invalid(values), aspect="auto", cmap=colour_map, interpolation="nearest")
    axes.set_xticks(range(12), MONTH_LETTERS)
    axes.set_yticks(range(len(years)), [str(year) for year in years])
    axes.set_xlabel("Month")
    axes.grid(visible=False)
    figure.colorbar(image, ax=axes, label=colour_label)


def generate_month_by_year(tables: dict[str, pandas.DataFrame], output_directory: Path) -> list[Path]:
    """Draw heat maps of wet-slot share and rain per wet slot by year and month."""
    table = tables[MONTH_BY_YEAR_TABLE_FILE].assign(wet_slot_share_percent=lambda rows: rows["wet_slot_share"] * 100)
    figure, axes_grid = matplotlib.pyplot.subplots(1, 2, figsize=figure_size("text_width", 0.36))
    axes_list = list(axes_grid)
    share, years = year_month_grid(table, "wet_slot_share_percent")
    intensity, _ = year_month_grid(table, "rain_per_wet_slot_mm")
    draw_heat_map(figure, axes_list[0], share, years, "Wet-Slot Share (%)")
    draw_heat_map(figure, axes_list[1], intensity, years, "Rain per Wet Slot (mm)")
    axes_list[0].set_ylabel("Year")
    add_panel_labels(axes_list)
    return save(figure, output_directory, TASK1_MONTH_BY_YEAR_FIGURE_FILE)


def generate_daily_cycle(tables: dict[str, pandas.DataFrame], output_directory: Path) -> list[Path]:
    """Draw wet-slot share and rain per wet slot by hour of day, one line per season."""
    table = tables[DAILY_CYCLE_BY_SEASON_TABLE_FILE]
    figure, axes_grid = matplotlib.pyplot.subplots(1, 2, sharex=True, figsize=figure_size("text_width", 0.38))
    axes_list = list(axes_grid)
    for season in MONSOON_SEASONS:
        rows = table[table["season"] == season].sort_values("hour")
        if rows.empty:
            continue
        line = {**SEASON_STYLES[season], "markersize": LINE_MARKER_SIZE}
        axes_list[0].plot(rows["hour"], rows["wet_slot_share"] * 100, label=SEASON_LABELS[season], **line)
        axes_list[1].plot(rows["hour"], rows["rain_per_wet_slot_mm"], **line)
    axes_list[0].set_ylabel("Wet-Slot Share (%)")
    axes_list[1].set_ylabel("Rain per Wet Slot (mm)")
    for axes in axes_list:
        finish_hour_axis(axes, "Hour of Day (SGT)")
    handles, labels = axes_list[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=4)
    add_panel_labels(axes_list)
    return save(figure, output_directory, TASK1_DAILY_CYCLE_FIGURE_FILE)


def add_season_ratios(table: pandas.DataFrame) -> pandas.DataFrame:
    """Return the monsoon season rows with `<measure>_ratio` columns: the value / the season's unweighted mean.

    A station without a value, or a season whose mean is 0, gets a null ratio.
    """
    rows = table[table["season"].isin(MONSOON_SEASONS)].assign(
        wet_slot_share_percent=lambda frame: frame["wet_slot_share"] * 100
    )
    for column, _, _ in STATION_MAP_MEASURES:
        island_mean = rows.groupby("season")[column].transform("mean")
        rows[f"{column}_ratio"] = (rows[column] / island_mean).replace([numpy.inf, -numpy.inf], numpy.nan)
    return rows


def ratio_normalization(rows: pandas.DataFrame) -> TwoSlopeNorm:
    """Return the colour scale centred at 1, from 1 - h to 1 + h, h the 98th percentile of |ratio - 1|."""
    ratios = pandas.concat([rows[f"{column}_ratio"] for column, _, _ in STATION_MAP_MEASURES]).dropna()
    half_width = float(numpy.quantile(numpy.abs(ratios - 1.0), RATIO_RANGE_QUANTILE)) if len(ratios) else 0.0
    if not half_width > 0:
        half_width = FALLBACK_RATIO_HALF_WIDTH
    return TwoSlopeNorm(vcenter=1.0, vmin=1.0 - half_width, vmax=1.0 + half_width)


def map_ticks(preferred: tuple[float, ...], limits: tuple[float, float]) -> list[float]:
    """Return the preferred ticks inside the limits, or 2 ticks from MaxNLocator when fewer than 2 fall inside."""
    inside = [tick for tick in preferred if limits[0] <= tick <= limits[1]]
    if len(inside) >= len(preferred):
        return inside
    return [float(tick) for tick in MaxNLocator(2).tick_values(*limits) if limits[0] <= tick <= limits[1]]


def draw_ratio_map(axes: Axes, rows: pandas.DataFrame, ratio_column: str, normalization: TwoSlopeNorm) -> None:
    """Draw one station map: dots coloured by the ratio, open grey circles where the ratio has no value."""
    known = rows[rows[ratio_column].notna()]
    unknown = rows[rows[ratio_column].isna()]
    axes.scatter(
        known["longitude_deg"],
        known["latitude_deg"],
        c=known[ratio_column],
        cmap=STATION_MAP_COLOUR_MAP,
        norm=normalization,
        s=STATION_DOT_AREA,
        edgecolors="black",
        linewidths=0.15,
    )
    axes.scatter(
        unknown["longitude_deg"],
        unknown["latitude_deg"],
        facecolors="none",
        edgecolors=COLORS["reference"],
        s=STATION_DOT_AREA,
        linewidths=0.4,
    )


def label_ratio_map(axes: Axes, rows: pandas.DataFrame, column: str, mean_format: str, panel_label: str) -> None:
    """Write the panel letter in the top-left corner and the island mean of the season in the bottom-right corner."""
    axes.text(
        0.03,
        0.96,
        panel_label,
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=STATION_MAP_FONT_SIZE["panel_label"],
        fontweight="bold",
    )
    island_mean = rows[column].mean()
    if pandas.notna(island_mean):
        axes.text(
            0.97,
            0.04,
            "mean " + mean_format.format(island_mean),
            transform=axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=STATION_MAP_FONT_SIZE["mean"],
        )


def generate_station_maps(tables: dict[str, pandas.DataFrame], output_directory: Path) -> list[Path]:
    """Draw 8 station maps: each station over the season's island mean, 2 measures (rows) by 4 seasons (columns)."""
    rows = add_season_ratios(tables[STATION_MAPS_BY_SEASON_TABLE_FILE])
    normalization = ratio_normalization(rows)
    longitude_limits = (rows["longitude_deg"].min() - MAP_MARGIN_DEG, rows["longitude_deg"].max() + MAP_MARGIN_DEG)
    latitude_limits = (rows["latitude_deg"].min() - MAP_MARGIN_DEG, rows["latitude_deg"].max() + MAP_MARGIN_DEG)
    layout = ConstrainedLayoutEngine(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.02)
    figure, axes_grid = matplotlib.pyplot.subplots(
        len(STATION_MAP_MEASURES),
        len(MONSOON_SEASONS),
        sharex=True,
        sharey=True,
        figsize=figure_size("text_width", STATION_MAP_ASPECT),
        layout=layout,
    )
    panel_labels = iter(f"({chr(ord('a') + index)})" for index in range(axes_grid.size))
    for row_index, (column, row_label, mean_format) in enumerate(STATION_MAP_MEASURES):
        for column_index, season in enumerate(MONSOON_SEASONS):
            axes = axes_grid[row_index, column_index]
            season_rows = rows[rows["season"] == season]
            draw_ratio_map(axes, season_rows, f"{column}_ratio", normalization)
            label_ratio_map(axes, season_rows, column, mean_format, next(panel_labels))
            axes.set_xlim(*longitude_limits)
            axes.set_ylim(*latitude_limits)
            axes.set_aspect(MAP_ASPECT)
            axes.set_xticks(map_ticks(STATION_MAP_LONGITUDE_TICKS, longitude_limits))
            axes.set_yticks(map_ticks(STATION_MAP_LATITUDE_TICKS, latitude_limits))
            axes.tick_params(labelsize=STATION_MAP_FONT_SIZE["tick"], length=2)
            axes.grid(linewidth=0.3, alpha=0.5)
            if row_index == 0:
                axes.set_title(SEASON_LABELS[season], fontsize=STATION_MAP_FONT_SIZE["title"])
            if column_index == 0:
                axes.set_ylabel(row_label + "\n\nLatitude (°N)", fontsize=STATION_MAP_FONT_SIZE["title"])
    colour_bar = figure.colorbar(
        ScalarMappable(norm=normalization, cmap=STATION_MAP_COLOUR_MAP),
        ax=list(axes_grid.flat),
        shrink=0.8,
        aspect=25,
        pad=0.01,
        extend="both",
    )
    colour_bar.set_label(
        "Station value / island mean of the season\n(drier < 1 < wetter)", fontsize=STATION_MAP_FONT_SIZE["colour_bar"]
    )
    colour_bar.ax.tick_params(labelsize=STATION_MAP_FONT_SIZE["colour_bar"])
    figure.supxlabel("Longitude (°E), west to east", fontsize=STATION_MAP_FONT_SIZE["x_label"])
    return save(figure, output_directory, TASK1_STATION_MAPS_FIGURE_FILE)


def generate_heavy_windows(tables: dict[str, pandas.DataFrame], output_directory: Path) -> list[Path]:
    """Draw station-days with a window above 20 mm per 1,000 present station-days, by year and by month."""
    table = tables[WINDOWS_OVER_20MM_TABLE_FILE]
    figure, axes_grid = matplotlib.pyplot.subplots(1, 2, sharey=True, figsize=figure_size("text_width", 0.34))
    axes_list = list(axes_grid)
    for axes, key, label in ((axes_list[0], "year", "Year"), (axes_list[1], "month", "Month")):
        sums = table.groupby(key)[["station_days_with_window", "present_station_days"]].sum()
        rate = sums["station_days_with_window"] / sums["present_station_days"] * 1000
        axes.bar(range(len(rate)), rate.to_numpy(), color=COLORS["primary"], width=0.7)
        if key == "year":
            tick_labels = [str(int(year)) for year in rate.index]
        else:
            tick_labels = [MONTH_LETTERS[int(month) - 1] for month in rate.index]
        axes.set_xticks(range(len(rate)), tick_labels)
        axes.set_xlabel(label)
        axes.grid(axis="x", visible=False)
    axes_list[0].set_ylabel("Days with Window > 20 mm\n(per 1,000 station-days)")
    add_panel_labels(axes_list)
    return save(figure, output_directory, TASK1_HEAVY_WINDOWS_FIGURE_FILE)


def events_by_season_and_year(tables: dict[str, pandas.DataFrame]) -> pandas.DataFrame:
    """Return rain events per 100 present station-days with seasons as columns and years as rows."""
    events = tables[RAIN_EVENTS_TABLE_FILE].groupby(["year", "season"])["events"].sum()
    station_days = tables[WINDOWS_OVER_20MM_TABLE_FILE].assign(
        season=lambda rows: rows["month"].map(MONSOON_SEASON_BY_MONTH)
    )
    present_station_days = station_days.groupby(["year", "season"])["present_station_days"].sum()
    rate = (events.reindex(present_station_days.index, fill_value=0) / present_station_days * 100).rename("rate")
    return rate.reset_index().pivot_table(index="year", columns="season", values="rate", aggfunc="first")


def weighted_mean_by_hour(table: pandas.DataFrame, column: str) -> pandas.Series:
    """Return the events-weighted mean of a per-row median column by onset hour."""
    rows = table[table["events"] > 0]
    weighted = (rows[column] * rows["events"]).groupby(rows["onset_hour"]).sum()
    return weighted / rows.groupby("onset_hour")["events"].sum()


def generate_rain_events(tables: dict[str, pandas.DataFrame], output_directory: Path) -> list[Path]:
    """Draw onset-hour shares, event rates per year, and duration and peak by onset hour, per season."""
    events = tables[RAIN_EVENTS_TABLE_FILE]
    rates = events_by_season_and_year(tables)
    figure, axes_grid = matplotlib.pyplot.subplots(2, 2, figsize=figure_size("text_width", 0.62))
    axes_list = list(axes_grid.flat)
    for season in MONSOON_SEASONS:
        rows = events[events["season"] == season]
        if rows.empty:
            continue
        line = {**SEASON_STYLES[season], "markersize": LINE_MARKER_SIZE}
        by_hour = rows.groupby("onset_hour")["events"].sum().reindex(range(24), fill_value=0)
        share = by_hour / by_hour.sum() * 100
        axes_list[0].plot(share.index, share.to_numpy(), label=SEASON_LABELS[season], **line)
        if season in rates:
            axes_list[1].plot(rates.index, rates[season].to_numpy(), **line)
        duration = weighted_mean_by_hour(rows, "median_duration_minutes")
        axes_list[2].plot(duration.index, duration.to_numpy(), **line)
        peak = weighted_mean_by_hour(rows, "median_peak_mm")
        axes_list[3].plot(peak.index, peak.to_numpy(), **line)
    axes_list[0].set_ylabel("Events in Season (%)")
    axes_list[1].set_ylabel("Events per 100\nStation-Days")
    axes_list[2].set_ylabel("Mean of Median\nDuration (min)")
    axes_list[3].set_ylabel("Mean of Median Peak\n(mm per 5 min)")
    for axes in (axes_list[0], axes_list[2], axes_list[3]):
        finish_hour_axis(axes, "Onset Hour (SGT)")
    axes_list[1].set_xlabel("Year")
    axes_list[1].set_xticks([int(year) for year in rates.index])
    handles, labels = axes_list[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=4)
    add_panel_labels(axes_list)
    return save(figure, output_directory, TASK1_RAIN_EVENTS_FIGURE_FILE)


def generate_exceedance(tables: dict[str, pandas.DataFrame], output_directory: Path) -> list[Path]:
    """Draw the share of complete 30-minute windows above each amount, one line per season, on log scales."""
    table = tables[EXCEEDANCE_BY_SEASON_TABLE_FILE]
    figure, axes = matplotlib.pyplot.subplots(figsize=figure_size("one_and_half", 0.62))
    for season in MONSOON_SEASONS:
        # A share of 0 has no place on a log scale.
        rows = table[(table["season"] == season) & (table["exceedance_share"] > 0)].sort_values("amount_index")
        if rows.empty:
            continue
        line = {**SEASON_STYLES[season], "markersize": LINE_MARKER_SIZE, "markevery": 3}
        axes.plot(rows["amount_30min_mm"], rows["exceedance_share"], label=SEASON_LABELS[season], **line)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xticks(EXCEEDANCE_AMOUNT_TICKS_MM, [f"{amount:g}" for amount in EXCEEDANCE_AMOUNT_TICKS_MM])
    axes.minorticks_off()
    axes.set_xlabel("30-Minute Rain Total (mm)")
    axes.set_ylabel("Share of Windows Above")
    axes.legend(loc="lower left")
    return save(figure, output_directory, TASK1_EXCEEDANCE_FIGURE_FILE)


FIGURE_GENERATORS: tuple[Callable[[dict[str, pandas.DataFrame], Path], list[Path]], ...] = (
    generate_years,
    generate_month_by_year,
    generate_daily_cycle,
    generate_station_maps,
    generate_heavy_windows,
    generate_rain_events,
    generate_exceedance,
)


def draw_task1_figures(tables: dict[str, pandas.DataFrame], figure_directory: Path) -> list[Path]:
    """Draw the 7 Task 1 figures into a folder and return the paths of the PDF and PNG files.

    Args:
        tables: The validated Task 1 tables by file name.
        figure_directory: The folder for the figure files, which must exist.

    Returns:
        The paths of the written files, PNG then PDF for each figure, in drawing order.
    """
    paths = []
    for generator in FIGURE_GENERATORS:
        style = "bar" if generator is generate_heavy_windows else "default"
        with figure_style(style):
            paths.extend(generator(tables, figure_directory))
    return paths
