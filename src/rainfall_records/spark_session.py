"""Local Spark session with the settings of config.toml.

Parquet timestamps are written as TIMESTAMP_MICROS (adjusted to UTC), so pyarrow and pandas read `slot_time` as a
UTC instant. The session time zone sets the day, week, month and year of a timestamp in Spark functions.

The driver JVM keeps the BLAS dot product (ddot) of the Java Vector API interpreted. Without a native BLAS library,
MLlib uses this ddot to sum the weighted tree outputs of a GBT model and the terms of a logistic regression score.
After the JIT compiles ddot, its sum of the vector lanes rounds in another order. With a compiled ddot, 2 scorings of
the 2023 smoke rows with one saved GBT model gave 178 of 645,848 probabilities 1 unit in the last place apart. In
local mode the executors run in the driver JVM, so the driver option applies to every Spark job.

A driver memory of `auto` is 70% of the physical memory, at most 200g and at least 1g, so the same config.toml
runs on a laptop and on a 64-core host.
"""

from __future__ import annotations

import os
import sys

from pyspark.sql import SparkSession

from src.config import SparkSettings

# The largest driver memory that `auto` gives, in GiB, and the share of the physical memory it takes below that.
AUTO_DRIVER_MEMORY_MAXIMUM_GIB = 200
AUTO_DRIVER_MEMORY_SHARE = 0.7
# The driver memory of `auto` when the physical memory cannot be read.
AUTO_DRIVER_MEMORY_FALLBACK = "4g"


def resolve_driver_memory(driver_memory: str) -> str:
    """Return the driver memory of config.toml, with `auto` replaced by a size in GiB from the physical memory."""
    if driver_memory != "auto":
        return driver_memory
    try:
        physical_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return AUTO_DRIVER_MEMORY_FALLBACK
    gibibytes = int(physical_bytes * AUTO_DRIVER_MEMORY_SHARE / 2**30)
    return f"{max(1, min(AUTO_DRIVER_MEMORY_MAXIMUM_GIB, gibibytes))}g"


DRIVER_JAVA_OPTIONS = "-XX:CompileCommand=quiet -XX:CompileCommand=exclude,dev.ludovic.netlib.blas.VectorBLAS::ddot*"


def start_spark_session(settings: SparkSettings, application_name: str) -> SparkSession:
    """Start or reuse a local Spark session.

    Args:
        settings: Master, driver memory, shuffle partitions and session time zone.
        application_name: The name that the Spark UI shows.

    Returns:
        The Spark session.
    """
    # Python workers must start with the interpreter of this environment, which has pyspark installed.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    session = (
        SparkSession.builder.master(settings.master)
        .appName(application_name)
        .config("spark.driver.memory", resolve_driver_memory(settings.driver_memory))
        .config("spark.driver.extraJavaOptions", DRIVER_JAVA_OPTIONS)
        .config("spark.sql.shuffle.partitions", str(settings.shuffle_partitions))
        .config("spark.sql.session.timeZone", settings.session_time_zone)
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    return session
