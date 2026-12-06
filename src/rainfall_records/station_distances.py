"""Distances between stations and the pairs of stations within a radius.

Distances are equirectangular: 111.0 km per degree of latitude and 110.6 km per degree of longitude. Input: a
station table with station_id, latitude_deg and longitude_deg. Output of `neighbour_pairs` (pandas) and
`neighbour_pairs_table` (Spark): station_id, neighbour_id and distance_km, one row per ordered pair of different
stations at most the radius apart.
"""

from __future__ import annotations

import math

import pandas
from pyspark.sql import DataFrame, SparkSession

KILOMETRES_PER_DEGREE_LATITUDE = 111.0
KILOMETRES_PER_DEGREE_LONGITUDE = 110.6


def distance_km(
    latitude_deg: float, longitude_deg: float, other_latitude_deg: float, other_longitude_deg: float
) -> float:
    """Return the equirectangular distance in km between two points given in degrees."""
    north_km = (latitude_deg - other_latitude_deg) * KILOMETRES_PER_DEGREE_LATITUDE
    east_km = (longitude_deg - other_longitude_deg) * KILOMETRES_PER_DEGREE_LONGITUDE
    return math.hypot(north_km, east_km)


def neighbour_pairs(stations: pandas.DataFrame, radius_km: float) -> pandas.DataFrame:
    """Return every ordered pair of different stations at most radius_km apart.

    Args:
        stations: One row per station with station_id, latitude_deg and longitude_deg.
        radius_km: The largest distance of a pair, in km.

    Returns:
        A table with station_id, neighbour_id and distance_km, sorted by station_id and neighbour_id.

    Raises:
        ValueError: When the table holds a station ID twice or the radius is not positive.
    """
    if radius_km <= 0:
        raise ValueError(f"neighbour radius {radius_km} km must be positive; fix neighbour_radius_km in config.toml")
    if stations["station_id"].duplicated().any():
        raise ValueError("the station table holds a station ID twice; rebuild stations.parquet")
    rows = []
    for station in stations.itertuples(index=False):
        for other in stations.itertuples(index=False):
            if station.station_id == other.station_id:
                continue
            distance = distance_km(station.latitude_deg, station.longitude_deg, other.latitude_deg, other.longitude_deg)
            if distance <= radius_km:
                rows.append((station.station_id, other.station_id, distance))
    pairs = pandas.DataFrame(rows, columns=["station_id", "neighbour_id", "distance_km"])
    return pairs.sort_values(["station_id", "neighbour_id"]).reset_index(drop=True)


def neighbour_pairs_table(session: SparkSession, stations: pandas.DataFrame, radius_km: float) -> DataFrame:
    """Return the pairs of `neighbour_pairs` as a Spark table of station_id, neighbour_id and distance_km.

    Raises:
        ValueError: When the table holds a station ID twice or the radius is not positive.
    """
    pairs = neighbour_pairs(stations, radius_km)
    rows = [
        (str(station_id), str(neighbour_id), float(distance))
        for station_id, neighbour_id, distance in zip(
            pairs["station_id"], pairs["neighbour_id"], pairs["distance_km"], strict=True
        )
    ]
    return session.createDataFrame(rows, schema="station_id string, neighbour_id string, distance_km double")
