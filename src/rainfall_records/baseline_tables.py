"""The climatology and lookup-table baselines: fitted on the training rows of a fold, applied to any feature rows.

Both tables are fitted on training rows expanded to the 7 training thresholds (threshold_blend), and each cell holds
the share of label 1 among its rows.

Climatology: P(label) by station_id, month and hour. A station's training slots are its feature-table rows in the
training years, label null or not. A station with at least `minimum_training_slots` (105,120, 1 year) uses its own
label rows. A station with fewer, or none, backs off to the label rows of the other stations within
`backoff_radius_km` (10 km), pooled for the same month and hour, without its own rows. Table columns: station_id,
month, hour, threshold_mm (the 7 training thresholds), probability, windows (label rows in the cell) and source
(`station` or `neighbours_10km`).

Lookup table: P(label) by 4 bins of rain_sum_30min_station_mm (0, up to 1, up to 5, above 5 mm) and 4 bins of
island_wet_share_30min (0, up to 0.1, up to 0.3, above 0.3). Table columns: rain_bin, wet_share_bin (0 to 3),
threshold_mm, probability, windows.

A cell with 0 training rows takes the training rate at that threshold: the share of label 1 among all training label
rows. An example is a short-history station with no other station within the radius.

`apply_*` returns the input rows with one probability column per training threshold, named by
threshold_blend.training_probability_column.

climatology.parquet (the model bundle): the climatology table of the training years in the columns of
CLIMATOLOGY_FILE_COLUMNS, one row per station, month, hour and training threshold, checked against
CLIMATOLOGY_FILE_SCHEMA when written and when read. `with_threshold_index` adds threshold_index back for
`apply_climatology_table`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas
import pandera.pandas as pandera
import pyarrow.dataset
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as spark_functions

from src.rainfall_records.station_distances import neighbour_pairs_table
from src.rainfall_records.threshold_blend import TRAINING_THRESHOLDS_MM, training_probability_column

CLIMATOLOGY_KEYS = ("station_id", "month", "hour")
LOOKUP_KEYS = ("rain_bin", "wet_share_bin")
STATION_SOURCE = "station"
NEIGHBOURS_SOURCE = "neighbours_10km"
# Upper edges of bins 1 and 2. Bin 0 holds exactly 0, and bin 3 holds the values above the last edge.
RAIN_BIN_EDGES_MM = (1.0, 5.0)
WET_SHARE_BIN_EDGES = (0.1, 0.3)
RAIN_BIN_FEATURE = "rain_sum_30min_station_mm"
WET_SHARE_BIN_FEATURE = "island_wet_share_30min"


def cell_counts(expanded: DataFrame, keys: Sequence[str]) -> DataFrame:
    """Return the label rows (windows) and the label-1 rows (positives) per cell and training threshold."""
    return expanded.groupBy(*keys, "threshold_index").agg(
        spark_functions.count(spark_functions.lit(1)).alias("windows"),
        spark_functions.sum("label").alias("positives"),
    )


def with_probability(cells: DataFrame, keys: Sequence[str]) -> DataFrame:
    """Return the cells with threshold_mm and probability = positives / windows."""
    threshold_by_index = spark_functions.create_map(
        *(spark_functions.lit(value) for pair in enumerate(TRAINING_THRESHOLDS_MM) for value in pair)
    )
    return cells.select(
        *keys,
        "threshold_index",
        spark_functions.element_at(threshold_by_index, spark_functions.col("threshold_index")).alias("threshold_mm"),
        (spark_functions.col("positives") / spark_functions.col("windows")).alias("probability"),
        spark_functions.col("windows").cast("long").alias("windows"),
    )


def fit_climatology_table(
    expanded_training: DataFrame,
    training_slots: DataFrame,
    stations: pandas.DataFrame,
    backoff_radius_km: float,
    minimum_training_slots: int,
) -> DataFrame:
    """Return the climatology table of one fold.

    Args:
        expanded_training: Training label rows expanded to the training thresholds, with station_id, month, hour,
            threshold_index and label.
        training_slots: One row per station with station_id and training_slots (feature-table rows in the training
            years, label null or not). A station without a row has 0 training slots.
        stations: The station table with station_id, latitude_deg and longitude_deg.
        backoff_radius_km: The radius of the back-off, in km.
        minimum_training_slots: The training slots from which a station uses its own rows.

    Returns:
        station_id, month, hour, threshold_index, threshold_mm, probability, windows and source.

    Raises:
        ValueError: When the station table holds a station ID twice or the radius is not positive.
    """
    session = expanded_training.sparkSession
    station_cells = cell_counts(expanded_training, CLIMATOLOGY_KEYS)
    pairs = neighbour_pairs_table(session, stations, backoff_radius_km)
    neighbour_cells = (
        station_cells.withColumnRenamed("station_id", "neighbour_id")
        .join(spark_functions.broadcast(pairs), on="neighbour_id")
        .groupBy(*CLIMATOLOGY_KEYS, "threshold_index")
        .agg(
            spark_functions.sum("windows").alias("windows"),
            spark_functions.sum("positives").alias("positives"),
        )
    )
    station_ids = session.createDataFrame(
        [(str(station_id),) for station_id in stations["station_id"]], "station_id string"
    )
    slots = spark_functions.coalesce(spark_functions.col("training_slots"), spark_functions.lit(0))
    station_history = station_ids.join(training_slots, on="station_id", how="left").select(
        "station_id", (slots >= minimum_training_slots).alias("own_history")
    )
    own = station_history.filter("own_history").select("station_id")
    short = station_history.filter("not own_history").select("station_id")
    own_cells = with_probability(
        station_cells.join(spark_functions.broadcast(own), on="station_id"), CLIMATOLOGY_KEYS
    ).withColumn("source", spark_functions.lit(STATION_SOURCE))
    backoff_cells = with_probability(
        neighbour_cells.join(spark_functions.broadcast(short), on="station_id"), CLIMATOLOGY_KEYS
    ).withColumn("source", spark_functions.lit(NEIGHBOURS_SOURCE))
    return own_cells.unionByName(backoff_cells)


def bin_column(value: Column, edges: Sequence[float]) -> Column:
    """Return the bin of a value: 0 for 0, 1 and 2 up to each edge, 3 above the last edge, null for null."""
    first_edge, second_edge = edges
    return (
        spark_functions.when(value == 0, 0)
        .when(value <= first_edge, 1)
        .when(value <= second_edge, 2)
        .when(value.isNotNull(), 3)
    )


def with_lookup_bins(rows: DataFrame) -> DataFrame:
    """Return the rows with rain_bin and wet_share_bin from their 30-minute rain and island wet share."""
    return rows.withColumn("rain_bin", bin_column(spark_functions.col(RAIN_BIN_FEATURE), RAIN_BIN_EDGES_MM)).withColumn(
        "wet_share_bin", bin_column(spark_functions.col(WET_SHARE_BIN_FEATURE), WET_SHARE_BIN_EDGES)
    )


def fit_lookup_table(expanded_training: DataFrame) -> DataFrame:
    """Return the lookup table of one fold.

    Args:
        expanded_training: Training label rows expanded to the training thresholds, with the two bin features,
            threshold_index and label.

    Returns:
        rain_bin, wet_share_bin, threshold_index, threshold_mm, probability and windows.
    """
    return with_probability(cell_counts(with_lookup_bins(expanded_training), LOOKUP_KEYS), LOOKUP_KEYS)


def apply_table(rows: DataFrame, table: DataFrame, keys: Sequence[str], training_rates: Sequence[float]) -> DataFrame:
    """Return the rows with one probability column per training threshold from a fitted table.

    Args:
        rows: Rows with the key columns of the table.
        table: A fitted table with the keys, threshold_index and probability.
        keys: The key columns.
        training_rates: The training rate at each training threshold, for cells with 0 training rows.

    Raises:
        ValueError: When training_rates does not hold one rate per training threshold.
    """
    if len(training_rates) != len(TRAINING_THRESHOLDS_MM):
        raise ValueError(f"{len(training_rates)} training rates given, one per training threshold expected")
    index = spark_functions.col("threshold_index")
    wide = table.groupBy(*keys).agg(
        *(
            spark_functions.max(
                spark_functions.when(index == threshold_index, spark_functions.col("probability"))
            ).alias(f"table_probability_{threshold_index}")
            for threshold_index in range(len(TRAINING_THRESHOLDS_MM))
        )
    )
    joined = rows.join(spark_functions.broadcast(wide), on=list(keys), how="left")
    return joined.select(
        *rows.columns,
        *(
            spark_functions.coalesce(
                spark_functions.col(f"table_probability_{threshold_index}"), spark_functions.lit(float(rate))
            ).alias(training_probability_column(threshold_index))
            for threshold_index, rate in enumerate(training_rates)
        ),
    )


def apply_climatology_table(rows: DataFrame, table: DataFrame, training_rates: Sequence[float]) -> DataFrame:
    """Return the rows with the climatology probability at each training threshold (see apply_table)."""
    return apply_table(rows, table, CLIMATOLOGY_KEYS, training_rates)


def apply_lookup_table(rows: DataFrame, table: DataFrame, training_rates: Sequence[float]) -> DataFrame:
    """Return the rows with the lookup-table probability at each training threshold (see apply_table)."""
    binned = with_lookup_bins(rows)
    return apply_table(binned, table, LOOKUP_KEYS, training_rates).drop(*LOOKUP_KEYS)


CLIMATOLOGY_FILE_COLUMNS = ("station_id", "month", "hour", "threshold_mm", "probability", "windows", "source")
CLIMATOLOGY_FILE_SCHEMA = pandera.DataFrameSchema(
    {
        "station_id": pandera.Column(str),
        "month": pandera.Column("int32", pandera.Check.in_range(1, 12), coerce=True),
        "hour": pandera.Column("int32", pandera.Check.in_range(0, 23), coerce=True),
        "threshold_mm": pandera.Column(float, pandera.Check.isin(TRAINING_THRESHOLDS_MM)),
        "probability": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
        "windows": pandera.Column("int64", pandera.Check.gt(0)),
        "source": pandera.Column(str, pandera.Check.isin([STATION_SOURCE, NEIGHBOURS_SOURCE])),
    },
    unique=["station_id", "month", "hour", "threshold_mm"],
    strict=True,
    ordered=True,
    name="climatology",
)


def write_climatology_file(table: DataFrame, path: Path) -> int:
    """Write a fitted climatology table as one Parquet file folder and check it against CLIMATOLOGY_FILE_SCHEMA.

    Returns:
        The rows that the schema check read.

    Raises:
        pandera.errors.SchemaErrors: When the written table breaks the schema.
    """
    ordered = table.select(*CLIMATOLOGY_FILE_COLUMNS).orderBy(*CLIMATOLOGY_KEYS, "threshold_mm")
    ordered.coalesce(1).write.parquet(str(path))
    return len(read_climatology_file(path))


def read_climatology_file(path: Path) -> pandas.DataFrame:
    """Read the climatology Parquet folder into pandas and check it against CLIMATOLOGY_FILE_SCHEMA.

    Raises:
        FileNotFoundError: When the folder does not exist.
        pandera.errors.SchemaErrors: When the table breaks the schema.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; refit the model bundle with model-training --fold final")
    table = pyarrow.dataset.dataset(path, format="parquet").to_table().to_pandas()
    return CLIMATOLOGY_FILE_SCHEMA.validate(table, lazy=True)


def with_threshold_index(table: DataFrame) -> DataFrame:
    """Return a table with threshold_mm at the training thresholds and the column threshold_index added."""
    index_by_threshold = spark_functions.create_map(
        *(
            spark_functions.lit(value)
            for index, threshold_mm in enumerate(TRAINING_THRESHOLDS_MM)
            for value in (
                threshold_mm,
                index,
            )
        )
    )
    return table.withColumn(
        "threshold_index", spark_functions.element_at(index_by_threshold, spark_functions.col("threshold_mm"))
    )
