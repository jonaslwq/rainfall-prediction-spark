"""The response file of rain-prediction and its pandera schema.

response.csv holds one row per request row, in request order:
    station_id, prediction_time (as written in the request) and threshold_mm (0.2 to 20 mm), the request columns.
    probability: P(rain in the next 30 minutes > threshold_mm), from 0 to 1.
    source: `model` when the model scored the row, `climatology` when a feature of the row is null.
    model_name: the model name of the bundle, one of PREDICTION_MODEL_NAMES.
"""

from __future__ import annotations

import pandera.pandas as pandera

from src.rainfall_records.data_schemas import PREDICTION_MODEL_NAMES
from src.rainfall_records.threshold_blend import MAXIMUM_THRESHOLD_MM, MINIMUM_THRESHOLD_MM

MODEL_SOURCE = "model"
CLIMATOLOGY_SOURCE = "climatology"
PREDICTION_RESPONSE_SCHEMA = pandera.DataFrameSchema(
    {
        "station_id": pandera.Column(str),
        "prediction_time": pandera.Column(str),
        "threshold_mm": pandera.Column(float, pandera.Check.in_range(MINIMUM_THRESHOLD_MM, MAXIMUM_THRESHOLD_MM)),
        "probability": pandera.Column(float, pandera.Check.in_range(0.0, 1.0)),
        "source": pandera.Column(str, pandera.Check.isin([MODEL_SOURCE, CLIMATOLOGY_SOURCE])),
        "model_name": pandera.Column(str, pandera.Check.isin(PREDICTION_MODEL_NAMES)),
    },
    strict=True,
    ordered=True,
    name="prediction_response",
)
