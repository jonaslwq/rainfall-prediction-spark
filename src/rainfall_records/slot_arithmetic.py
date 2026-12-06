"""Slot arithmetic for 5-minute station readings.

A slot is round(epoch seconds / 300) as int64, with halves rounded up. A reading stamped 10:39:59 or 10:40:00 lands
in the slot that starts at 10:40:00. The slot time is slot x 300 epoch seconds.

The monsoon season of a slot comes from the month of its slot time in Singapore time:
    - northeast: December to March
    - inter_monsoon_1: April and May
    - southwest: June to September
    - inter_monsoon_2: October and November.
"""

from __future__ import annotations

import calendar
import math

from pyspark.sql import Column
from pyspark.sql import functions as spark_functions

SLOT_SECONDS = 300
SLOTS_PER_DAY = 288
SLOTS_PER_HOUR = 12
MONSOON_SEASONS = ("northeast", "inter_monsoon_1", "southwest", "inter_monsoon_2")
MONSOON_SEASON_BY_MONTH = {
    1: "northeast",
    2: "northeast",
    3: "northeast",
    4: "inter_monsoon_1",
    5: "inter_monsoon_1",
    6: "southwest",
    7: "southwest",
    8: "southwest",
    9: "southwest",
    10: "inter_monsoon_2",
    11: "inter_monsoon_2",
    12: "northeast",
}


def slot_from_timestamp(timestamp: Column) -> Column:
    """Return the slot of a Spark timestamp column as int64."""
    epoch_seconds = spark_functions.unix_timestamp(timestamp)
    # Integer arithmetic gives round-half-up without floating-point error.
    return spark_functions.floor((epoch_seconds + SLOT_SECONDS // 2) / SLOT_SECONDS).cast("long")


def slot_from_epoch_seconds(epoch_seconds: float) -> int:
    """Return the slot of an instant in epoch seconds by the rule of slot_from_timestamp.

    Fractions of a second are dropped first, as Spark's unix_timestamp does, then halves round up: 150 s after a slot
    start gives the next slot.
    """
    return (math.floor(epoch_seconds) + SLOT_SECONDS // 2) // SLOT_SECONDS


def slot_time_from_slot(slot: Column) -> Column:
    """Return the Spark timestamp at the start of a slot."""
    return spark_functions.timestamp_seconds(slot * SLOT_SECONDS)


def slots_in_year(year: int) -> int:
    """Return the number of slots in a calendar year: 105,120, or 105,408 in a leap year."""
    days = 366 if calendar.isleap(year) else 365
    return days * SLOTS_PER_DAY
