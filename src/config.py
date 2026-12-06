"""Data root, artifact file names and the run parameters of config.toml.

The data root is `data_root/` in the repository folder unless the environment variable `RAINFALL_DATA_ROOT` names
another folder, and the global `--data-root` option overrides both. Under the data root, `bronze/` holds the
downloaded CSV files, and `silver/<run name>/`, `gold/<run name>/`, `runs/<run name>/` and `models/<run name>/` hold
one folder per run.

`config.toml` at the repository root holds the editable run parameters. `load_configuration` reads it into frozen
dataclasses. This module imports the standard library only.
"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
CONFIGURATION_FILE = REPOSITORY_ROOT / "config.toml"
UV_LOCK_FILE = REPOSITORY_ROOT / "uv.lock"

# A folder next to the code, so that a fresh copy runs on any machine. git ignores it.
DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data_root"
DATA_ROOT_ENVIRONMENT_VARIABLE = "RAINFALL_DATA_ROOT"

# Layer folders under the data root.
BRONZE_DIRECTORY_NAME = "bronze"
SILVER_LAYER = "silver"
GOLD_LAYER = "gold"
RUNS_LAYER = "runs"
# models/<run name>/ holds the model bundle of a final model-training run.
MODELS_LAYER = "models"
LAYERS = (SILVER_LAYER, GOLD_LAYER, RUNS_LAYER, MODELS_LAYER)
# A rerun replaces a run folder under <layer>/smoke/. Every other run folder is written once.
SMOKE_FOLDER_NAME = "smoke"

# Bronze file names. The year in the name is the year of the readings in the file.
BRONZE_FILE_GLOB = "HistoricalRainfallacrossSingapore*.csv"
BRONZE_FILE_YEAR_PATTERN = r"HistoricalRainfallacrossSingapore(\d{4})\.csv$"
BRONZE_FILE_NAME_FORMAT = "HistoricalRainfallacrossSingapore{year}.csv"
# A download writes `.<bronze file name>.partial` in the bronze folder and renames it when complete.
PARTIAL_FILE_SUFFIX = ".partial"

# Run folder files.
SUMMARY_FILE = "summary.json"
GIT_DIFF_FILE = "git_diff.patch"
READINGS_FILE = "readings.parquet"
STATIONS_FILE = "stations.parquet"
FLAGGED_STATION_DAYS_FILE = "flagged_station_days.csv"
BLOCKED_STATION_WEEKS_FILE = "blocked_station_weeks.csv"
TASK1_DIRECTORY = "task1"
YEARS_TABLE_FILE = "years.csv"
MONTH_BY_YEAR_TABLE_FILE = "month_by_year.csv"
DAILY_CYCLE_BY_SEASON_TABLE_FILE = "daily_cycle_by_season.csv"
STATION_MAPS_BY_SEASON_TABLE_FILE = "station_maps_by_season.csv"
WINDOWS_OVER_20MM_TABLE_FILE = "windows_over_20mm.csv"
RAIN_EVENTS_TABLE_FILE = "rain_events.csv"
EXCEEDANCE_BY_SEASON_TABLE_FILE = "exceedance_by_season.csv"
# Report assets: a run folder of report-assets holds figures/ and tables/, and --output-directory copies both.
FIGURES_DIRECTORY = "figures"
TABLES_DIRECTORY = "tables"
TASK1_NUMBERS_TEX_FILE = "task1_numbers.tex"
TASK1_NUMBERS_CSV_FILE = "task1_numbers.csv"
TASK1_YEARS_FIGURE_FILE = "task1_years.pdf"
TASK1_MONTH_BY_YEAR_FIGURE_FILE = "task1_month_by_year.pdf"
TASK1_DAILY_CYCLE_FIGURE_FILE = "task1_daily_cycle.pdf"
TASK1_STATION_MAPS_FIGURE_FILE = "task1_station_maps.pdf"
TASK1_HEAVY_WINDOWS_FIGURE_FILE = "task1_heavy_windows.pdf"
TASK1_RAIN_EVENTS_FIGURE_FILE = "task1_rain_events.pdf"
TASK1_EXCEEDANCE_FIGURE_FILE = "task1_exceedance.pdf"
# Task 2 report assets: the number macros, the metric table, the tables behind the skill and importance figures, the
# values that combine 2 or more source cells, and the 4 figures.
TASK2_NUMBERS_TEX_FILE = "task2_numbers.tex"
TASK2_NUMBERS_CSV_FILE = "task2_numbers.csv"
TASK2_METRICS_TABLE_FILE = "task2_metrics.tex"
TASK2_TEST_SKILL_FILE = "task2_test_skill.csv"
TASK2_FEATURE_IMPORTANCE_FILE = "task2_feature_importance.csv"
TASK2_DERIVED_VALUES_FILE = "task2_derived_values.csv"
TASK2_RELIABILITY_FIGURE_FILE = "task2_reliability.pdf"
TASK2_SKILL_BY_THRESHOLD_FIGURE_FILE = "task2_skill_by_threshold.pdf"
TASK2_SKILL_BY_SLICE_FIGURE_FILE = "task2_skill_by_slice.pdf"
TASK2_FEATURE_IMPORTANCE_FIGURE_FILE = "task2_feature_importance.pdf"
# Task 2 feature table (gold, partitioned by year).
FEATURE_TABLE_FILE = "feature_table.parquet"
# Task 2 model scores (runs): one row per station-slot and evaluation threshold.
PREDICTIONS_FILE = "predictions.parquet"
# Task 2 unblended model scores of a logistic_regression or gbt fold run (runs): one row per station-slot with the
# probability at each of the 7 training thresholds, read back for the blend and by a calibration run.
TRAINING_THRESHOLD_PREDICTIONS_FILE = "training_threshold_predictions.parquet"
# Task 2 fitted Spark PipelineModel of each fold of a fitted model (runs): fold_models/<fold year>/.
FOLD_MODELS_DIRECTORY = "fold_models"
# Task 2 evaluation tables (runs): metrics per model, fold, slice and threshold, reliability bins, the skill against
# the lookup table, and on the test split the day-resample ranges of the Brier difference with the lookup table.
EVALUATION_METRICS_FILE = "metrics.csv"
RELIABILITY_FILE = "reliability.csv"
SKILL_SUMMARY_FILE = "skill_summary.csv"
BRIER_DIFFERENCE_RANGES_FILE = "brier_difference_ranges.csv"
# Task 2 model bundle (models/<run name>/ of a final logistic_regression or gbt run): the Spark PipelineModel, one
# isotonic map per training threshold in isotonic_maps/<index>/ (with a calibration run), the climatology table of
# the training years, the station table, the feature settings, and bundle.json with the SHA-256 of every other file.
BUNDLE_MODEL_DIRECTORY = "model"
ISOTONIC_MAPS_DIRECTORY = "isotonic_maps"
CLIMATOLOGY_FILE = "climatology.parquet"
FEATURE_SETTINGS_FILE = "feature_settings.json"
BUNDLE_MANIFEST_FILE = "bundle.json"
# Task 2 rain-prediction output (runs): the response CSV and the features built for each request row.
RESPONSE_FILE = "response.csv"
REQUEST_FEATURES_FILE = "request_features.parquet"


@dataclasses.dataclass(frozen=True)
class SparkSettings:
    """Settings of the local Spark session."""

    master: str
    driver_memory: str
    shuffle_partitions: int
    session_time_zone: str


@dataclasses.dataclass(frozen=True)
class DownloadSettings:
    """The data.gov.sg dataset API, its request limits, the manual route and the dataset IDs by year."""

    api_base_url: str
    manual_download_url: str
    seconds_between_requests: float
    maximum_retries: int
    maximum_polls: int
    request_timeout_seconds: float
    user_agent: str
    dataset_ids: dict[str, str]


@dataclasses.dataclass(frozen=True)
class SmokeSettings:
    """Stations and days of month of the smoke sample."""

    stations: tuple[str, ...]
    days_of_month: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class CleaningSettings:
    """Parameters of the faulty-day and blocked-week rules."""

    faulty_day_cutoff_mm: float
    faulty_day_list_cutoff_mm: float
    faulty_day_neighbour_ratio: float
    neighbour_radius_km: float
    blocked_week_minimum_present_slots: int
    blocked_week_neighbour_median_mm: float


@dataclasses.dataclass(frozen=True)
class FeatureSettings:
    """Parameters of the station features."""

    fill_radius_km: float


@dataclasses.dataclass(frozen=True)
class TrainingSettings:
    """Parameters of the fold models."""

    climatology_backoff_radius_km: float
    climatology_minimum_training_slots: int
    logistic_regression_maximum_iterations: int
    logistic_regression_regularization: float
    gbt_maximum_depth: int
    gbt_maximum_iterations: int
    gbt_step_size: float
    gbt_subsampling_rate: float


@dataclasses.dataclass(frozen=True)
class Configuration:
    """All run parameters of config.toml."""

    spark: SparkSettings
    download: DownloadSettings
    smoke: SmokeSettings
    cleaning: CleaningSettings
    features: FeatureSettings
    training: TrainingSettings

    def as_dictionary(self) -> dict[str, object]:
        """Return the configuration as plain JSON-ready values."""
        return dataclasses.asdict(self)


def load_configuration(path: Path = CONFIGURATION_FILE) -> Configuration:
    """Read config.toml into a frozen Configuration.

    Args:
        path: The TOML file to read.

    Returns:
        The run parameters.

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: When a section or a key is missing or unknown.
    """
    if not path.is_file():
        raise FileNotFoundError(f"configuration file {path} does not exist; restore config.toml at the repository root")
    content = tomllib.loads(path.read_text(encoding="utf-8"))
    try:
        smoke = content["smoke"]
        return Configuration(
            spark=SparkSettings(**content["spark"]),
            download=DownloadSettings(
                **{**content["download"], "dataset_ids": dict(content["download"]["dataset_ids"])}
            ),
            smoke=SmokeSettings(stations=tuple(smoke["stations"]), days_of_month=tuple(smoke["days_of_month"])),
            cleaning=CleaningSettings(**content["cleaning"]),
            features=FeatureSettings(**content["features"]),
            training=TrainingSettings(**content["training"]),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"configuration file {path} has a missing or unknown key: {error}") from error


def resolve_data_root(command_line_value: str | None) -> Path:
    """Return the data root: the command-line value, else the environment variable, else the default.

    Args:
        command_line_value: The value of `--data-root`, or None when the option is absent.

    Returns:
        The absolute data root.
    """
    if command_line_value:
        return Path(command_line_value).resolve()
    environment_value = os.environ.get(DATA_ROOT_ENVIRONMENT_VARIABLE)
    if environment_value:
        return Path(environment_value).resolve()
    return DEFAULT_DATA_ROOT
