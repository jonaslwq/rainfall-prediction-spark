"""model-evaluation: Brier score, ROC AUC, slices, reliability and skill against the lookup table of prediction runs.

Modules in flow order:
    measure_predictions: the Spark measurements of one prediction run: the MLlib evaluators per fold, slice and
        threshold, the reliability bins and the day sums.
    summarise_skill: skill_vs_lookup, the primary metric and the day-resample ranges of the Brier difference.
    cli: the command line of the step.
"""
