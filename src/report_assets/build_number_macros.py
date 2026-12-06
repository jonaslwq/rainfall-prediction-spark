r"""Number macros of Task 1 and Task 2: one LaTeX macro per measured number, and a CSV that names the source of each.

Writes the text of two files for each task:
    task1_numbers.tex, task2_numbers.tex: a comment header, then one `\newcommand{\<Name>}{<text>}` line per macro.
    task1_numbers.csv, task2_numbers.csv: macro, source_file, row_key, column, aggregation, value, format, formatted
        (the columns of NUMBER_MACROS_SCHEMA), one row per macro, in the order of the .tex file.

Each macro reads one value from a source file:
    row_key: for a CSV table, a filter of `name=value` pairs joined by `;` (empty for every row), for example
        `year=2019;panel=all`. A pair `name>=value` keeps the rows whose column is at least the whole number value.
        For summary.json, a key path such as `counts.rows_read`, and column is empty.
    aggregation: `cell` (the filter selects at most 1 row), `sum` (the sum of the column over the selected rows),
        `ratio_sum:<numerator column>/<denominator column>` (the sum of the numerator column / the sum of the
        denominator column over the selected rows, with column empty), `argmax:<ranking column>` or
        `argmin:<ranking column>` (the column of the selected row with the highest or lowest ranking value). Ties go
        to the first row in the order of the key columns year, month, season, hour and station_id.
    format: `percent_1dp` (value x 100 with 1 decimal, then `\%`), `decimal_1dp`, `decimal_2dp`, `decimal_3dp`,
        `decimal_4dp`, `times_1000_1dp` and `times_1000_3dp` (value x 1,000 with 1 or 3 decimals), `integer` (digits
        only, for a whole number), `integer_thousands` (rounded to a whole number, a comma every 3 digits),
        `millimetres_0dp` (whole millimetres with a comma every 3 digits, without the unit) and `text` (the value as
        it is).

The 149 Task 1 macros read the 7 Task 1 tables and the silver run's summary.json. HeavyWindowDaysPerThousand<Year>
is the ratio of sums station_days_with_window / present_station_days over the months of the year, which weights each
month by its present station-days. The station rankings (WettestStation, DriestStation and their annual totals) skip
short records, because a short record can rank first on a few wet or dry weeks. A ranked station has all-seasons
present_slots of at least floor(largest all-seasons present_slots / STATION_MINIMUM_DIVISOR). The row_key records
that minimum as a whole number, for example `season=all;present_slots>=101047`.

A value that does not exist (a null cell, a filter that selects no row, a ratio whose denominator sum is 0, or a
ranking column without a value) has an empty `value` and the macro text `n/a`. A key path that is absent from
summary.json raises ValueError. Macro names hold letters only: years and numbers are written in words, for example
`\WetSlotShareTwentyNineteen`, and a name that starts with `Panel` reads a `complete_75` row of years.csv.

The 93 Task 2 macros read the evaluation files of one validation and one test run of model-evaluation, the tables
that report-assets derives (task2_test_skill.csv, task2_feature_importance.csv and task2_derived_values.csv), and
the summaries of the training runs. The shipped model is the model of the bundle's feature_settings.json, `Shipped`
in a macro name. Its run is the input run of the test evaluation whose summary has that model_name. Thresholds are
written in words with `Mm`, for example `OneMm` and `PointTwoMm`. The 83 macros of task2_macro_specifications have
the aggregation `cell`:
    Brier<Model><T> (times_1000_3dp) and RocAuc<Model><T> (decimal_3dp) for the shipped model, Climatology and
        LookupTable at the 5 success thresholds, from the test metrics.csv, slice all: 30 macros.
    SkillShipped<T> (decimal_3dp, from task2_test_skill.csv, slice all), BrierDifferenceLowShipped<T> and
        BrierDifferenceHighShipped<T> (times_1000_3dp, low_2_5 and high_97_5 of the test
        brier_difference_ranges.csv): 15 macros.
    TestRows<T> and TestPositives<T> (integer_thousands) of the shipped model, from the test metrics.csv: 10 macros.
    ValidationSkill<Model> (decimal_4dp) for the 4 fitted models, climatology and lookup_table, the fold `mean` row
        of the validation skill_summary.csv: 6 macros, n/a for a model the run does not name.
    FitSeconds<Model> (integer_thousands) for logistic_regression and gbt: fit_seconds of the 2023 fold in the
        summary.json of the training run of that model that the validation run names. A model that the validation run
        does not name gets n/a, with the validation run's summary.json as source_file: 2 macros.
    SkillDryNow<T> and SkillWetNow<T> (decimal_3dp): the shipped model's skill_vs_lookup of task2_test_skill.csv on
        the dry_now slice, slice_value true and false: 10 macros.
    Importance<Group> (percent_1dp): the importance of a feature group of task2_feature_importance.csv, for example
        ImportanceNearbyRain for `nearby rain`: 6 macros.
    MeanSkillShippedTest (decimal_4dp): skill_vs_lookup of the shipped model in the test skill_summary.csv, fold
        final. TestRowsAll, NullFeatureRowsTest and FitSecondsShippedFinal (integer_thousands): the key paths
        counts.folds.final.test_slots, counts.folds.final.test_null_feature_rows and fit_seconds.final of the shipped
        run's summary.json: 4 macros.
The 10 macros of build_task2_assets.derived_value_macros read task2_derived_values.csv.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas

from src.config import (
    DAILY_CYCLE_BY_SEASON_TABLE_FILE,
    EXCEEDANCE_BY_SEASON_TABLE_FILE,
    MONTH_BY_YEAR_TABLE_FILE,
    RAIN_EVENTS_TABLE_FILE,
    STATION_MAPS_BY_SEASON_TABLE_FILE,
    SUMMARY_FILE,
    WINDOWS_OVER_20MM_TABLE_FILE,
    YEARS_TABLE_FILE,
)
from src.rainfall_records.data_schemas import (
    ALL_SEASONS,
    FIRST_YEAR,
    LAST_YEAR,
    MEAN_FOLD,
    NOT_AVAILABLE_TEXT,
    NUMBER_MACROS_SCHEMA,
)
from src.rainfall_records.slot_arithmetic import MONSOON_SEASONS
from src.rainfall_records.threshold_blend import SUCCESS_THRESHOLDS_MM

# The filter name of a macro that reads a key path of a summary.json.
KEY_PATH_FILTER = "key_path"
# Key columns in the tie order of argmax and argmin.
KEY_COLUMN_ORDER = ("year", "month", "season", "hour", "station_id")
# The exceedance macros read the grid amount 0.2 x 500^(25/39) = 10.74 mm.
EXCEEDANCE_AMOUNT_INDEX = 25
# The grid amounts are the same in every season, so the amount macro reads the northeast row.
EXCEEDANCE_AMOUNT_SEASON = "northeast"
RATIO_SUM_PREFIX = "ratio_sum:"
# A ranked station has at least 1/8 of the present slots of the station with the longest record.
STATION_MINIMUM_DIVISOR = 8
STATION_MINIMUM_COLUMN = "present_slots"
# The southwest monsoon hour whose rain per wet slot the report cites, 03:00 to 03:59 local time.
SOUTHWEST_NIGHT_HOUR = 3
SUMMARY_COUNT_MACROS = {
    "rows_read": "RowsRead",
    "duplicate_slot": "DuplicateSlots",
    "stations": "CleanedStations",
    "flagged_days_100mm": "FlaggedDaysHundredMillimetres",
    "blocked_weeks": "BlockedWeeks",
}
YEARS_COLUMN_MACROS = {
    "wet_slot_share": ("WetSlotShare", "percent_1dp"),
    "rain_per_wet_slot_mm": ("RainPerWetSlot", "decimal_2dp"),
    "frequency_anomaly": ("FrequencyAnomaly", "decimal_2dp"),
    "intensity_anomaly": ("IntensityAnomaly", "decimal_2dp"),
    "equivalent_annual_total_mm": ("EquivalentAnnualTotal", "millimetres_0dp"),
    "stations": ("Stations", "integer_thousands"),
}
# Characters that LaTeX reads as commands, which a `text` value must not hold.
LATEX_SPECIAL_CHARACTERS = set("\\{}$&#^_%~")
UNITS_IN_WORDS = (
    "Zero",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Eleven",
    "Twelve",
    "Thirteen",
    "Fourteen",
    "Fifteen",
    "Sixteen",
    "Seventeen",
    "Eighteen",
    "Nineteen",
)
TENS_IN_WORDS = ("", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety")


@dataclasses.dataclass(frozen=True)
class MacroSpecification:
    """Where one macro reads its value and how it formats it."""

    macro: str
    source: str
    row_filters: tuple[tuple[str, str], ...]
    column: str
    aggregation: str
    number_format: str
    minimum_filters: tuple[tuple[str, int], ...] = ()

    @property
    def row_key(self) -> str:
        """Return the row_key text: the filter pairs and minimum pairs, or the key path for a summary.json source."""
        if self.row_filters and self.row_filters[0][0] == KEY_PATH_FILTER:
            return self.row_filters[0][1]
        pairs = [f"{name}={value}" for name, value in self.row_filters]
        pairs += [f"{name}>={minimum}" for name, minimum in self.minimum_filters]
        return ";".join(pairs)


@dataclasses.dataclass(frozen=True)
class MacroSource:
    """A source file of Task 2 macros: its path under the data root and its content.

    Attributes:
        path: The path written into source_file.
        table: The table of a CSV source, or None.
        summary: The parsed summary.json of a summary source, or None. A summary source with neither a table nor a
            summary gives every macro that reads it the text n/a.
    """

    path: Path
    table: pandas.DataFrame | None = None
    summary: dict[str, object] | None = None


def number_in_words(number: int) -> str:
    """Return a number from 0 to 99 in words with capitals and no spaces, for example 21 as TwentyOne.

    Raises:
        ValueError: When the number is outside 0 to 99.
    """
    if not 0 <= number <= 99:
        raise ValueError(f"number {number} must be from 0 to 99")
    if number < len(UNITS_IN_WORDS):
        return UNITS_IN_WORDS[number]
    tens, units = divmod(number, 10)
    return TENS_IN_WORDS[tens] + (UNITS_IN_WORDS[units] if units else "")


def year_in_words(year: int) -> str:
    """Return a year as two halves in words, for example 2019 as TwentyNineteen and 2021 as TwentyTwentyOne."""
    return number_in_words(year // 100) + number_in_words(year % 100)


def identifier_in_words(identifier: str) -> str:
    """Return a snake-case name as letters only, for example inter_monsoon_1 as InterMonsoonOne and gbt as Gbt."""
    return "".join(
        number_in_words(int(part)) if part.isdigit() else part.capitalize() for part in identifier.split("_")
    )


def years_macros() -> list[MacroSpecification]:
    """Return the years.csv macros: 6 columns for each year and both panels."""
    specifications = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for panel, prefix in (("all", ""), ("complete_75", "Panel")):
            for column, (name, number_format) in YEARS_COLUMN_MACROS.items():
                specifications.append(
                    MacroSpecification(
                        macro=f"{prefix}{name}{year_in_words(year)}",
                        source=YEARS_TABLE_FILE,
                        row_filters=(("year", str(year)), ("panel", panel)),
                        column=column,
                        aggregation="cell",
                        number_format=number_format,
                    )
                )
    return specifications


def ranking_macros(minimum_present_slots: int) -> list[MacroSpecification]:
    """Return the macros of the highest and lowest rows: daily cycle peaks, months and station totals.

    Args:
        minimum_present_slots: The smallest all-seasons present_slots of a ranked station.
    """
    specifications = []
    for season in MONSOON_SEASONS:
        filters = (("season", season),)
        for column, name, number_format in (
            ("hour", "PeakHour", "integer"),
            ("wet_slot_share", "PeakHourWetSlotShare", "percent_1dp"),
        ):
            specifications.append(
                MacroSpecification(
                    f"{name}{identifier_in_words(season)}",
                    DAILY_CYCLE_BY_SEASON_TABLE_FILE,
                    filters,
                    column,
                    "argmax:wet_slot_share",
                    number_format,
                )
            )
    for direction, name in (("argmax", "WettestMonth"), ("argmin", "DriestMonth")):
        for column, suffix, number_format in (
            ("year", "Year", "integer"),
            ("month", "Month", "integer"),
            ("wet_slot_share", "WetSlotShare", "percent_1dp"),
        ):
            specifications.append(
                MacroSpecification(
                    f"{name}{suffix}",
                    MONTH_BY_YEAR_TABLE_FILE,
                    (),
                    column,
                    f"{direction}:wet_slot_share",
                    number_format,
                )
            )
    for direction, name in (("argmax", "WettestStation"), ("argmin", "DriestStation")):
        for column, suffix, number_format in (
            ("station_id", "", "text"),
            ("equivalent_annual_total_mm", "AnnualTotal", "millimetres_0dp"),
        ):
            specifications.append(
                MacroSpecification(
                    f"{name}{suffix}",
                    STATION_MAPS_BY_SEASON_TABLE_FILE,
                    (("season", ALL_SEASONS),),
                    column,
                    f"{direction}:equivalent_annual_total_mm",
                    number_format,
                    minimum_filters=((STATION_MINIMUM_COLUMN, minimum_present_slots),),
                )
            )
    return specifications


def event_macros() -> list[MacroSpecification]:
    """Return the macros of heavy windows per year, rain events per season and exceedance per season."""
    specifications = [
        MacroSpecification(
            f"HeavyWindows{year_in_words(year)}",
            WINDOWS_OVER_20MM_TABLE_FILE,
            (("year", str(year)),),
            "windows",
            "sum",
            "integer_thousands",
        )
        for year in range(FIRST_YEAR, LAST_YEAR + 1)
    ]
    specifications.extend(
        MacroSpecification(
            f"HeavyWindowDaysPerThousand{year_in_words(year)}",
            WINDOWS_OVER_20MM_TABLE_FILE,
            (("year", str(year)),),
            "",
            f"{RATIO_SUM_PREFIX}station_days_with_window/present_station_days",
            "times_1000_1dp",
        )
        for year in range(FIRST_YEAR, LAST_YEAR + 1)
    )
    for season in MONSOON_SEASONS:
        for column, name in (("events", "RainEvents"), ("excluded_events", "ExcludedRainEvents")):
            specifications.append(
                MacroSpecification(
                    f"{name}{identifier_in_words(season)}",
                    RAIN_EVENTS_TABLE_FILE,
                    (("season", season),),
                    column,
                    "sum",
                    "integer_thousands",
                )
            )
    specifications.extend(
        MacroSpecification(
            f"ExceedanceShare{identifier_in_words(season)}",
            EXCEEDANCE_BY_SEASON_TABLE_FILE,
            (("season", season), ("amount_index", str(EXCEEDANCE_AMOUNT_INDEX))),
            "exceedance_share",
            "cell",
            "percent_1dp",
        )
        for season in MONSOON_SEASONS
    )
    return specifications


def single_cell_macros() -> list[MacroSpecification]:
    """Return the exceedance grid amount of the exceedance share macros and the southwest 03:00 rain per wet slot."""
    return [
        MacroSpecification(
            "ExceedanceAmountMm",
            EXCEEDANCE_BY_SEASON_TABLE_FILE,
            (("season", EXCEEDANCE_AMOUNT_SEASON), ("amount_index", str(EXCEEDANCE_AMOUNT_INDEX))),
            "amount_30min_mm",
            "cell",
            "decimal_2dp",
        ),
        MacroSpecification(
            f"RainPerWetSlotSouthwest{number_in_words(SOUTHWEST_NIGHT_HOUR)}Hours",
            DAILY_CYCLE_BY_SEASON_TABLE_FILE,
            (("season", "southwest"), ("hour", str(SOUTHWEST_NIGHT_HOUR))),
            "rain_per_wet_slot_mm",
            "cell",
            "decimal_2dp",
        ),
    ]


def station_minimum_slots(stations: pandas.DataFrame) -> int:
    """Return floor(largest all-seasons present_slots / STATION_MINIMUM_DIVISOR) of station_maps_by_season.csv.

    A table without an all-seasons row gives 0, and the station rankings then select no row.
    """
    all_seasons = stations.loc[stations["season"] == ALL_SEASONS, STATION_MINIMUM_COLUMN]
    if all_seasons.empty:
        return 0
    return int(all_seasons.max()) // STATION_MINIMUM_DIVISOR


def summary_macros() -> list[MacroSpecification]:
    """Return the macros of the cleaning counts in the silver run's summary.json."""
    return [
        MacroSpecification(name, SUMMARY_FILE, ((KEY_PATH_FILTER, f"counts.{count}"),), "", "cell", "integer_thousands")
        for count, name in SUMMARY_COUNT_MACROS.items()
    ]


def task1_macro_specifications(minimum_present_slots: int) -> list[MacroSpecification]:
    """Return the 149 Task 1 macros in the order of task1_numbers.tex.

    Args:
        minimum_present_slots: The smallest all-seasons present_slots of a ranked station, from station_minimum_slots.
    """
    return [
        *years_macros(),
        *ranking_macros(minimum_present_slots),
        *event_macros(),
        *single_cell_macros(),
        *summary_macros(),
    ]


def native_value(value: object) -> object | None:
    """Return a pandas or numpy scalar as a Python value, and None for a null value."""
    if value is None or (not isinstance(value, str) and bool(pandas.isna(value))):  # type: ignore[call-overload]
        return None
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def require_columns(table: pandas.DataFrame, specification: MacroSpecification, columns: list[str]) -> None:
    """Check that a table holds every column that a macro reads.

    Raises:
        ValueError: When a column is absent, with the macro and the source file in the message.
    """
    for name in columns:
        if name not in table.columns:
            raise ValueError(f"macro {specification.macro}: {specification.source} has no column {name}")


def select_rows(table: pandas.DataFrame, specification: MacroSpecification) -> pandas.DataFrame:
    """Return the rows of a table that match every `name=value` filter and reach every `name>=value` minimum.

    Raises:
        ValueError: When a filter names a column that the table lacks.
    """
    require_columns(table, specification, [name for name, _ in specification.row_filters])
    require_columns(table, specification, [name for name, _ in specification.minimum_filters])
    selected = table
    for name, wanted in specification.row_filters:
        selected = selected[selected[name].astype(str) == wanted]
    for name, minimum in specification.minimum_filters:
        selected = selected[selected[name] >= minimum]
    return selected


def ratio_of_sums(selected: pandas.DataFrame, specification: MacroSpecification) -> object | None:
    """Return the sum of the numerator column / the sum of the denominator column of a `ratio_sum` macro.

    Returns:
        The ratio, or None when the denominator sum is 0, so that 0 of 0 gives n/a and not a division error.

    Raises:
        ValueError: When the table lacks the numerator or the denominator column.
    """
    numerator_column, denominator_column = specification.aggregation.removeprefix(RATIO_SUM_PREFIX).split("/")
    require_columns(selected, specification, [numerator_column, denominator_column])
    denominator = selected[denominator_column].sum()
    if denominator == 0:
        return None
    return native_value(selected[numerator_column].sum() / denominator)


def resolve_table_value(table: pandas.DataFrame, specification: MacroSpecification) -> object | None:
    """Return the value of a macro from a Task 1 table, or None when it does not exist.

    Raises:
        ValueError: When a filter or a ratio names a column that the table lacks, or a `cell` filter selects 2 rows
            or more.
    """
    selected = select_rows(table, specification)
    if selected.empty:
        return None
    aggregation = specification.aggregation
    if aggregation == "cell":
        if len(selected) > 1:
            raise ValueError(
                f"macro {specification.macro}: row_key {specification.row_key} selects {len(selected)} rows of "
                f"{specification.source}, expected 1"
            )
        return native_value(selected[specification.column].iloc[0])
    if aggregation == "sum":
        return native_value(selected[specification.column].sum())
    if aggregation.startswith(RATIO_SUM_PREFIX):
        return ratio_of_sums(selected, specification)
    direction, ranking_column = aggregation.split(":")
    ordered = selected.sort_values([name for name in KEY_COLUMN_ORDER if name in selected], kind="stable")
    ordered = ordered[ordered[ranking_column].notna()]
    if ordered.empty:
        return None
    # idxmax and idxmin return the first row with the extreme value, so ties go to the first row in key order.
    best_label = ordered[ranking_column].idxmax() if direction == "argmax" else ordered[ranking_column].idxmin()
    return native_value(ordered.loc[best_label, specification.column])


def resolve_summary_value(summary: dict[str, object], key_path: str) -> object | None:
    """Return the value at a dotted key path of a summary.

    Raises:
        ValueError: When a key of the path is absent, because each summary macro reads a count that the cleaning
            step must write.
    """
    value: object = summary
    for key in key_path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"summary.json has no key {key_path}, which the macro list requires")
        value = value[key]
    return value


def format_value(value: object | None, specification: MacroSpecification, source_file: str) -> str:
    """Return the macro text of a value by its format, or n/a for a missing value.

    Args:
        value: The resolved value, None when it does not exist.
        specification: The macro, its row key and its format.
        source_file: The source file path that error messages name.

    Raises:
        ValueError: When a number format gets a value that is not a number, the integer format gets a value with a
            fraction, a text value holds a LaTeX special character, or the format is unknown. The message names the
            macro, the source file and the row key.
    """
    if value is None:
        return NOT_AVAILABLE_TEXT
    number_format = specification.number_format
    origin = f"macro {specification.macro} ({source_file}, row_key {specification.row_key!r})"
    if number_format == "text":
        text = str(value)
        if LATEX_SPECIAL_CHARACTERS & set(text):
            raise ValueError(f"{origin}: text value {text!r} holds a LaTeX special character")
        return text
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{origin}: value {value!r} is not a number for the format {number_format}") from error
    if number_format == "integer" and not number.is_integer():
        raise ValueError(f"{origin}: value {value!r} must be a whole number for the format {number_format}")
    formatters = {
        "percent_1dp": lambda: f"{number * 100:.1f}\\%",
        "decimal_1dp": lambda: f"{number:.1f}",
        "decimal_2dp": lambda: f"{number:.2f}",
        "decimal_3dp": lambda: f"{number:.3f}",
        "decimal_4dp": lambda: f"{number:.4f}",
        "times_1000_1dp": lambda: f"{number * 1000:.1f}",
        "times_1000_3dp": lambda: f"{number * 1000:.3f}",
        "integer": lambda: f"{int(number)}",
        "integer_thousands": lambda: f"{number:,.0f}",
        "millimetres_0dp": lambda: f"{number:,.0f}",
    }
    if number_format not in formatters:
        raise ValueError(f"{origin}: format {number_format!r} is unknown")
    return formatters[number_format]()


def value_text(value: object | None) -> str:
    """Return the value column text: empty for a missing value, repr for a float so that it reads back exactly."""
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def build_number_rows(
    tables: dict[str, pandas.DataFrame],
    table_sources: dict[str, Path],
    summary: dict[str, object],
    summary_source: Path,
) -> pandas.DataFrame:
    """Resolve and format every Task 1 macro.

    Args:
        tables: The Task 1 tables by file name.
        table_sources: The path of each table under the data root, written into source_file.
        summary: The silver run's summary.json.
        summary_source: The path of that summary.json under the data root.

    Returns:
        The rows of task1_numbers.csv, validated against NUMBER_MACROS_SCHEMA.

    Raises:
        ValueError: When the code finds no source value for a macro, the value cannot take the macro's format, or
            the rows break the schema.
    """
    rows = []
    minimum_present_slots = station_minimum_slots(tables[STATION_MAPS_BY_SEASON_TABLE_FILE])
    for specification in task1_macro_specifications(minimum_present_slots):
        if specification.source == SUMMARY_FILE:
            value = resolve_summary_value(summary, specification.row_key)
            source_file = summary_source
        else:
            value = resolve_table_value(tables[specification.source], specification)
            source_file = table_sources[specification.source]
        rows.append(number_row(specification, value, source_file))
    return NUMBER_MACROS_SCHEMA.validate(pandas.DataFrame(rows), lazy=True)


def number_row(specification: MacroSpecification, value: object | None, source_file: Path) -> dict[str, str]:
    """Return the CSV row of one macro with its formatted text.

    Raises:
        ValueError: When the value cannot take the macro's format.
    """
    return {
        "macro": specification.macro,
        "source_file": source_file.as_posix(),
        "row_key": specification.row_key,
        "column": specification.column,
        "aggregation": specification.aggregation,
        "value": value_text(value),
        "format": specification.number_format,
        "formatted": format_value(value, specification, source_file.as_posix()),
    }


def render_macro_file(numbers: pandas.DataFrame, header_lines: list[str]) -> str:
    """Return the text of task1_numbers.tex: comment lines, then one newcommand line per macro."""
    comments = [f"% {line}" for line in header_lines]
    commands = [f"\\newcommand{{\\{row.macro}}}{{{row.formatted}}}" for row in numbers.itertuples(index=False)]
    return "\n".join([*comments, *commands]) + "\n"


# Source keys of the Task 2 macros, each mapped to a MacroSource by the caller.
TEST_METRICS_SOURCE = "test_metrics"
TEST_RANGES_SOURCE = "test_ranges"
TEST_SKILL_SOURCE = "test_skill"
VALIDATION_SKILL_SOURCE = "validation_skill"
TEST_SKILL_SUMMARY_SOURCE = "test_skill_summary"
FEATURE_IMPORTANCE_SOURCE = "feature_importance"
DERIVED_VALUES_SOURCE = "derived_values"
SHIPPED_SUMMARY_SOURCE = "shipped_summary"
SHIPPED_MACRO_NAME = "Shipped"
CLIMATOLOGY_MODEL = "climatology"
LOOKUP_MODEL = "lookup_table"
VALIDATION_SKILL_MODELS = (
    "logistic_regression",
    "gbt",
    "gbt_calibrated",
    "logistic_regression_calibrated",
    CLIMATOLOGY_MODEL,
    LOOKUP_MODEL,
)
FIT_SECONDS_MODELS = ("logistic_regression", "gbt")
FIT_SECONDS_FOLD = "2023"
FINAL_FOLD = "final"
SKILL_COLUMN = "skill_vs_lookup"
# Macro name part to the dry_now slice_value of the skill on dry-now and wet-now rows.
DRY_NOW_SLICE_MACROS = {"DryNow": "true", "WetNow": "false"}
# Macro name to the key path of the shipped run's summary.json.
SHIPPED_RUN_MACROS = {
    "TestRowsAll": "counts.folds.final.test_slots",
    "NullFeatureRowsTest": "counts.folds.final.test_null_feature_rows",
    "FitSecondsShippedFinal": "fit_seconds.final",
}


def threshold_in_words(threshold_mm: float) -> str:
    """Return a success threshold in words with its unit, for example 0.2 as PointTwoMm and 20.0 as TwentyMm.

    Raises:
        ValueError: When the threshold is neither 0.2 nor a whole number from 0 to 99.
    """
    if threshold_mm == 0.2:
        return "PointTwoMm"
    if not float(threshold_mm).is_integer():
        raise ValueError(f"threshold {threshold_mm} mm has no name in words; use 0.2 or a whole number of mm")
    return f"{number_in_words(int(threshold_mm))}Mm"


def threshold_text(threshold_mm: float) -> str:
    """Return a threshold as the text of a row_key filter, the way pandas writes the float: 0.2, 1.0, 20.0."""
    return repr(float(threshold_mm))


def fit_seconds_source(model_name: str) -> str:
    """Return the source key of the training summary of a model."""
    return f"fit_seconds:{model_name}"


def all_slice_filters(model_name: str, threshold_mm: float) -> tuple[tuple[str, str], ...]:
    """Return the row filters of a model's slice `all` row at a threshold of metrics.csv or task2_test_skill.csv."""
    return (
        ("model_name", model_name),
        ("slice_name", "all"),
        ("slice_value", "all"),
        ("threshold_mm", threshold_text(threshold_mm)),
    )


def test_metric_macros(shipped_model: str, thresholds_mm: tuple[float, ...]) -> list[MacroSpecification]:
    """Return the Brier and ROC AUC macros of the shipped model and both baselines on the test split."""
    specifications: list[MacroSpecification] = []
    for column, prefix, number_format in (("brier", "Brier", "times_1000_3dp"), ("roc_auc", "RocAuc", "decimal_3dp")):
        for model_name, name in (
            (shipped_model, SHIPPED_MACRO_NAME),
            (CLIMATOLOGY_MODEL, identifier_in_words(CLIMATOLOGY_MODEL)),
            (LOOKUP_MODEL, identifier_in_words(LOOKUP_MODEL)),
        ):
            specifications.extend(
                MacroSpecification(
                    f"{prefix}{name}{threshold_in_words(threshold_mm)}",
                    TEST_METRICS_SOURCE,
                    all_slice_filters(model_name, threshold_mm),
                    column,
                    "cell",
                    number_format,
                )
                for threshold_mm in thresholds_mm
            )
    return specifications


def shipped_test_macros(shipped_model: str, thresholds_mm: tuple[float, ...]) -> list[MacroSpecification]:
    """Return the shipped model's test skill, Brier difference range, rows and positives at each threshold."""
    specifications: list[MacroSpecification] = []
    for threshold_mm in thresholds_mm:
        words = threshold_in_words(threshold_mm)
        range_filters = (("model_name", shipped_model), ("threshold_mm", threshold_text(threshold_mm)))
        specifications += [
            MacroSpecification(
                f"Skill{SHIPPED_MACRO_NAME}{words}",
                TEST_SKILL_SOURCE,
                all_slice_filters(shipped_model, threshold_mm),
                SKILL_COLUMN,
                "cell",
                "decimal_3dp",
            ),
            MacroSpecification(
                f"BrierDifferenceLow{SHIPPED_MACRO_NAME}{words}",
                TEST_RANGES_SOURCE,
                range_filters,
                "low_2_5",
                "cell",
                "times_1000_3dp",
            ),
            MacroSpecification(
                f"BrierDifferenceHigh{SHIPPED_MACRO_NAME}{words}",
                TEST_RANGES_SOURCE,
                range_filters,
                "high_97_5",
                "cell",
                "times_1000_3dp",
            ),
        ]
    for column, prefix in (("rows", "TestRows"), ("positives", "TestPositives")):
        specifications.extend(
            MacroSpecification(
                f"{prefix}{threshold_in_words(threshold_mm)}",
                TEST_METRICS_SOURCE,
                all_slice_filters(shipped_model, threshold_mm),
                column,
                "cell",
                "integer_thousands",
            )
            for threshold_mm in thresholds_mm
        )
    return specifications


def validation_macros() -> list[MacroSpecification]:
    """Return the validation skill of the 6 named models and the 2023 fit seconds of LR and GBT."""
    specifications = [
        MacroSpecification(
            f"ValidationSkill{identifier_in_words(model_name)}",
            VALIDATION_SKILL_SOURCE,
            (("model_name", model_name), ("fold", MEAN_FOLD)),
            SKILL_COLUMN,
            "cell",
            "decimal_4dp",
        )
        for model_name in VALIDATION_SKILL_MODELS
    ]
    specifications.extend(
        MacroSpecification(
            f"FitSeconds{identifier_in_words(model_name)}",
            fit_seconds_source(model_name),
            ((KEY_PATH_FILTER, f"fit_seconds.{FIT_SECONDS_FOLD}"),),
            "",
            "cell",
            "integer_thousands",
        )
        for model_name in FIT_SECONDS_MODELS
    )
    return specifications


def shipped_slice_macros(shipped_model: str, thresholds_mm: tuple[float, ...]) -> list[MacroSpecification]:
    """Return the shipped model's test skill on dry-now and wet-now rows at each threshold."""
    return [
        MacroSpecification(
            f"Skill{name}{threshold_in_words(threshold_mm)}",
            TEST_SKILL_SOURCE,
            (
                ("model_name", shipped_model),
                ("slice_name", "dry_now"),
                ("slice_value", slice_value),
                ("threshold_mm", threshold_text(threshold_mm)),
            ),
            SKILL_COLUMN,
            "cell",
            "decimal_3dp",
        )
        for name, slice_value in DRY_NOW_SLICE_MACROS.items()
        for threshold_mm in thresholds_mm
    ]


def importance_macros(feature_groups: tuple[str, ...]) -> list[MacroSpecification]:
    """Return the importance of each feature group, for example `nearby rain` as ImportanceNearbyRain."""
    return [
        MacroSpecification(
            "Importance" + "".join(word.capitalize() for word in group.split()),
            FEATURE_IMPORTANCE_SOURCE,
            (("feature_group", group),),
            "importance",
            "cell",
            "percent_1dp",
        )
        for group in feature_groups
    ]


def shipped_run_macros(shipped_model: str) -> list[MacroSpecification]:
    """Return the shipped model's mean test skill, and the test counts and fit seconds of its final run."""
    return [
        MacroSpecification(
            "MeanSkillShippedTest",
            TEST_SKILL_SUMMARY_SOURCE,
            (("model_name", shipped_model), ("fold", FINAL_FOLD)),
            SKILL_COLUMN,
            "cell",
            "decimal_4dp",
        ),
        *(
            MacroSpecification(
                macro, SHIPPED_SUMMARY_SOURCE, ((KEY_PATH_FILTER, key_path),), "", "cell", "integer_thousands"
            )
            for macro, key_path in SHIPPED_RUN_MACROS.items()
        ),
    ]


def task2_macro_specifications(shipped_model: str, feature_groups: tuple[str, ...]) -> list[MacroSpecification]:
    """Return the 83 Task 2 macros of the evaluation runs, the bundle and the shipped run, in task2_numbers.tex order.

    Args:
        shipped_model: The model name of the bundle.
        feature_groups: The feature groups of task2_feature_importance.csv, in table order.
    """
    return [
        *test_metric_macros(shipped_model, SUCCESS_THRESHOLDS_MM),
        *shipped_test_macros(shipped_model, SUCCESS_THRESHOLDS_MM),
        *validation_macros(),
        *shipped_slice_macros(shipped_model, SUCCESS_THRESHOLDS_MM),
        *importance_macros(feature_groups),
        *shipped_run_macros(shipped_model),
    ]


def build_task2_number_rows(
    shipped_model: str,
    sources: dict[str, MacroSource],
    feature_groups: tuple[str, ...],
    derived_specifications: list[MacroSpecification],
) -> pandas.DataFrame:
    """Resolve and format every Task 2 macro.

    Args:
        shipped_model: The model name of the bundle, which the test macros of `Shipped` read.
        sources: The source of each source key of task2_macro_specifications and of the derived macros, with
            fit_seconds_source(model) for the training summary of LR and GBT.
        feature_groups: The feature groups of task2_feature_importance.csv, in table order.
        derived_specifications: The macros of task2_derived_values.csv, which follow the other macros.

    Returns:
        The rows of task2_numbers.csv, validated against NUMBER_MACROS_SCHEMA.

    Raises:
        ValueError: When one of these holds:
            - a source key has no source
            - a filter selects 2 rows or more
            - a named summary lacks a key path of a macro
            - a value cannot take its format
            - the rows break the schema.
    """
    rows = []
    for specification in [*task2_macro_specifications(shipped_model, feature_groups), *derived_specifications]:
        if specification.source not in sources:
            raise ValueError(f"macro {specification.macro}: no source file for {specification.source}")
        source = sources[specification.source]
        value: object | None = None
        if source.table is not None:
            value = resolve_table_value(source.table, specification)
        elif source.summary is not None:
            value = resolve_summary_value(source.summary, specification.row_key)
        rows.append(number_row(specification, value, source.path))
    return NUMBER_MACROS_SCHEMA.validate(pandas.DataFrame(rows), lazy=True)
