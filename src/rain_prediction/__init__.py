"""rain-prediction: the probability of rain above a threshold in the next 30 minutes for request rows, from a bundle.

Modules in flow order:
    cli: the command line of the step. The features come from rainfall_records.station_features, the isotonic maps
        and the blend from rainfall_records.threshold_blend, and the climatology from rainfall_records.baseline_tables.
"""
