"""Find, read and parse the bronze CSV files.

Input: 1 to 8 files `HistoricalRainfallacrossSingapore<year>.csv` with a header and 12 text columns: date,
timestamp (ISO 8601 with +08:00), update_timestamp, station_id, station_name, station_device_id,
location_longitude, location_latitude, reading_update_timestamp, reading_value (mm per 5 minutes), reading_type and
reading_unit. Every column is read as text, then parsed.

Parsed columns: station_id, station_name, latitude_deg, longitude_deg, reading_time and update_time (timestamps),
rain_mm (double), file_year (the year in the file name), slot (int64), slot_time and year (of the slot time in the
session time zone).
"""

from __future__ import annotations

import re
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as spark_functions
from pyspark.sql.types import StringType, StructField, StructType

from src.config import BRONZE_FILE_GLOB, BRONZE_FILE_YEAR_PATTERN
from src.rainfall_records.data_schemas import BRONZE_COLUMNS
from src.rainfall_records.slot_arithmetic import slot_from_timestamp, slot_time_from_slot

BRONZE_SCHEMA = StructType([StructField(name, StringType()) for name in BRONZE_COLUMNS])
MAXIMUM_BRONZE_FILES = 8


def find_bronze_files(bronze_directory: Path) -> list[Path]:
    """Return the bronze CSV files of a folder, sorted by name.

    Raises:
        FileNotFoundError: When the folder does not exist or holds no bronze file.
        ValueError: When the folder holds more than 8 bronze files.
    """
    if not bronze_directory.is_dir():
        raise FileNotFoundError(f"bronze folder {bronze_directory} does not exist; run readings-download first")
    files = sorted(
        path for path in bronze_directory.glob(BRONZE_FILE_GLOB) if re.search(BRONZE_FILE_YEAR_PATTERN, path.name)
    )
    if not files:
        raise FileNotFoundError(f"bronze folder {bronze_directory} holds no {BRONZE_FILE_GLOB}; run readings-download")
    if len(files) > MAXIMUM_BRONZE_FILES:
        raise ValueError(f"bronze folder {bronze_directory} holds {len(files)} files, at most {MAXIMUM_BRONZE_FILES}")
    return files


def read_parsed_readings(session: SparkSession, files: list[Path]) -> DataFrame:
    """Read the bronze files as text and return one parsed row per CSV row.

    A text value that does not parse becomes null in its parsed column, and `parse_failed` is true for that row.
    """
    raw = session.read.csv([str(path) for path in files], header=True, schema=BRONZE_SCHEMA, mode="PERMISSIVE")
    parsed = raw.select(
        spark_functions.col("station_id"),
        spark_functions.col("station_name"),
        spark_functions.col("location_latitude").cast("double").alias("latitude_deg"),
        spark_functions.col("location_longitude").cast("double").alias("longitude_deg"),
        spark_functions.to_timestamp("timestamp").alias("reading_time"),
        spark_functions.to_timestamp("update_timestamp").alias("update_time"),
        spark_functions.col("reading_value").cast("double").alias("rain_mm"),
        spark_functions.regexp_extract(spark_functions.input_file_name(), BRONZE_FILE_YEAR_PATTERN, 1)
        .cast("int")
        .alias("file_year"),
    )
    with_slot = parsed.withColumn("slot", slot_from_timestamp(spark_functions.col("reading_time")))
    with_slot_time = with_slot.withColumn("slot_time", slot_time_from_slot(spark_functions.col("slot")))
    return with_slot_time.withColumn("year", spark_functions.year("slot_time").cast("int")).withColumn(
        "parse_failed",
        spark_functions.col("station_id").isNull()
        | spark_functions.col("reading_time").isNull()
        | spark_functions.col("rain_mm").isNull()
        | spark_functions.col("latitude_deg").isNull()
        | spark_functions.col("longitude_deg").isNull(),
    )


def count_rows_by_file_year(parsed: DataFrame) -> dict[int, dict[str, int]]:
    """Return, for each file year, the rows read, the rows that failed to parse and the rows of another slot year."""
    rows = (
        parsed.groupBy("file_year")
        .agg(
            spark_functions.count(spark_functions.lit(1)).alias("rows_read"),
            spark_functions.sum(spark_functions.col("parse_failed").cast("long")).alias("rows_unparsed"),
            spark_functions.sum((spark_functions.col("year") != spark_functions.col("file_year")).cast("long")).alias(
                "rows_outside_file_year"
            ),
        )
        .collect()
    )
    return {
        int(row["file_year"]): {
            "rows_read": int(row["rows_read"]),
            "rows_unparsed": int(row["rows_unparsed"] or 0),
            "rows_outside_file_year": int(row["rows_outside_file_year"] or 0),
        }
        for row in rows
    }
