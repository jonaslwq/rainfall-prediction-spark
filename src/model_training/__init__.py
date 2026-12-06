"""model-training: one model per walk-forward fold, scored on the fold year at the 29 evaluation thresholds.

Modules in flow order:
    split_fold_rows: the training and validation rows of a fold, and their counts.
    fit_fold_models: the fit function of each model name.
    write_model_bundle: the model bundle of a final logistic_regression or gbt run, and its folders.
    cli: the command line of the step. The thresholds and the blend come from rainfall_records.threshold_blend, and
        the baseline tables from rainfall_records.baseline_tables.
"""
