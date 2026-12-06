"""Rainfall pipeline packages.

Modules in flow order:
    config: the data root, the artifact file names and the run parameters of config.toml.
    rainfall_records: code that several steps share.
    readings_download: the yearly rainfall CSV files from the data.gov.sg API into bronze.
    readings_cleaning: bronze CSV files to the 5-minute grid in silver.
    pattern_analysis: Task 1 tables in gold from the silver grid.
    feature_building: the Task 2 feature table in gold from the silver grid.
    model_training: one model per walk-forward fold, scored on the fold year at the 29 evaluation thresholds.
    model_evaluation: Brier score, ROC AUC, slices, reliability and skill against the lookup table.
    rain_prediction: the probability of rain above a threshold in the next 30 minutes for request rows.
    report_assets: report figures, tables and number macros.
"""
