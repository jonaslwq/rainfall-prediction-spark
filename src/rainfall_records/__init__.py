"""Code that the pipeline steps share.

Modules in flow order:
    spark_session: the local Spark session with the settings of config.toml.
    slot_arithmetic: slot numbers and slot times of 5-minute readings.
    station_distances: equirectangular distances between stations and the neighbour pairs within a radius.
    station_features: the 23 station features and the next-30-minute amount of a prediction slot.
    threshold_blend: the training and evaluation thresholds, the label, the log-T blend and the running minimum.
    baseline_tables: the climatology and lookup-table baselines, fitted per fold and applied to feature rows.
    run_records: run folders, input runs, the run summary and the step command wrapper.
    data_schemas: pandera schemas of the silver and gold files, and their readers.
    prediction_response: the pandera schema of the rain-prediction response file.
    figure_style: the house style of report figures: colours, sizes, fonts and the PNG and PDF writer.
"""
