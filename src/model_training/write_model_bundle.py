"""The model bundle of a final logistic_regression or gbt run, written to `models/<run name>/`.

Files of the bundle:
    model/: the Spark PipelineModel of the final fit.
    isotonic_maps/<index>/: with a calibration run, the 7 MLlib IsotonicRegressionModel maps, index 0 to 6 in the
        order of the training thresholds.
    climatology.parquet: the climatology table of 2017 to 2023 in the columns of
        baseline_tables.CLIMATOLOGY_FILE_COLUMNS.
    stations.parquet: a copy of the station table of the input run.
    feature_settings.json: model_name, feature_columns (in order), training_thresholds_mm, training_rates (the share
        of label 1 among the training label rows at each training threshold, for a climatology cell without rows),
        negative_fraction, fill_radius_km and calibration_run (or null).
    bundle.json: the SHA-256 of every other file of the bundle, by path relative to the bundle, written last.

A final run checks that both of its folders, `models/<run name>/` and `runs/<run name>/`, are free before it makes
either of them.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path

from pyspark.ml.regression import IsotonicRegressionModel
from pyspark.sql import DataFrame

from src.config import (
    BUNDLE_MANIFEST_FILE,
    BUNDLE_MODEL_DIRECTORY,
    CLIMATOLOGY_FILE,
    FEATURE_SETTINGS_FILE,
    ISOTONIC_MAPS_DIRECTORY,
    MODELS_LAYER,
    RUNS_LAYER,
    STATIONS_FILE,
    Configuration,
)
from src.model_training.fit_fold_models import WEIGHTED_MODELS, FittedPipelineModel
from src.rainfall_records.baseline_tables import write_climatology_file
from src.rainfall_records.run_records import (
    check_new_run_directory,
    folder_file_hashes,
    prepare_run_directory,
    write_text_atomically,
)
from src.rainfall_records.station_features import FEATURE_COLUMNS
from src.rainfall_records.threshold_blend import TRAINING_THRESHOLDS_MM, save_isotonic_maps

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class FinalModelBundle:
    """What the model bundle holds besides the PipelineModel.

    Attributes:
        model_name: The name of the shipped model, `<model>_calibrated` with isotonic maps.
        maps: The 7 isotonic maps, or None without a calibration run.
        calibration_run: `runs/<run name>` of the calibration run, or None.
        climatology: The climatology table of the training years.
        training_rates: The share of label 1 among the training label rows at each training threshold.
        stations_path: The station table of the input run, copied into the bundle.
    """

    model_name: str
    maps: tuple[IsotonicRegressionModel, ...] | None
    calibration_run: str | None
    climatology: DataFrame
    training_rates: tuple[float, ...]
    stations_path: Path


def write_model_bundle(
    bundle_directory: Path,
    model: FittedPipelineModel,
    bundle: FinalModelBundle,
    configuration: Configuration,
    args: argparse.Namespace,
) -> dict[str, str]:
    """Write the model bundle into its empty folder, bundle.json last, and return the SHA-256 of each bundle file.

    Raises:
        pandera.errors.SchemaErrors: When the written climatology table breaks its schema.
    """
    model.save(bundle_directory / BUNDLE_MODEL_DIRECTORY)
    if bundle.maps is not None:
        save_isotonic_maps(bundle.maps, bundle_directory / ISOTONIC_MAPS_DIRECTORY)
    climatology_rows = write_climatology_file(bundle.climatology, bundle_directory / CLIMATOLOGY_FILE)
    logger.info("bundle climatology: %d rows", climatology_rows)
    stations_copy = bundle_directory / f".{STATIONS_FILE}.partial"
    stations_copy.write_bytes(bundle.stations_path.read_bytes())
    stations_copy.replace(bundle_directory / STATIONS_FILE)
    settings = {
        "model_name": bundle.model_name,
        "feature_columns": list(FEATURE_COLUMNS),
        "training_thresholds_mm": list(TRAINING_THRESHOLDS_MM),
        "training_rates": list(bundle.training_rates),
        "negative_fraction": args.negative_fraction,
        "fill_radius_km": configuration.features.fill_radius_km,
        "calibration_run": bundle.calibration_run,
    }
    write_text_atomically(bundle_directory / FEATURE_SETTINGS_FILE, json.dumps(settings, indent=2) + "\n")
    hashes = folder_file_hashes(bundle_directory, BUNDLE_MANIFEST_FILE)
    write_text_atomically(bundle_directory / BUNDLE_MANIFEST_FILE, json.dumps(hashes, indent=2) + "\n")
    return hashes


def prepare_final_directories(data_root: Path, run_name: str, model_name: str) -> tuple[Path | None, str | None, Path]:
    """Create the bundle folder (for logistic_regression and gbt) and the run folder of a final run.

    Both folders are checked before either is made, so a refused name leaves no folder behind.

    Returns:
        The bundle folder or None, `models/<run name>` or None, and the run folder.

    Raises:
        ValueError: When the run name is invalid or a folder exists outside smoke/.
    """
    writes_bundle = model_name in WEIGHTED_MODELS
    if writes_bundle:
        check_new_run_directory(data_root, MODELS_LAYER, run_name)
    check_new_run_directory(data_root, RUNS_LAYER, run_name)
    bundle_directory = prepare_run_directory(data_root, MODELS_LAYER, run_name) if writes_bundle else None
    model_run = f"{MODELS_LAYER}/{run_name}" if writes_bundle else None
    return bundle_directory, model_run, prepare_run_directory(data_root, RUNS_LAYER, run_name)
