"""report-assets: report figures, tables and number macros from the Task 1 tables and the Task 2 evaluation runs.

Modules in flow order:
    draw_task1_figures: the 7 Task 1 figures as PDF and PNG.
    build_number_macros: one LaTeX macro per measured number of Task 1 and Task 2, and the source of each in a CSV.
    build_task2_assets: the Task 2 test skill, feature importance and derived values tables, the metric table and
        the 4 figures. The derived values read the predictions.parquet of the shipped model's training run.
    cli: the command line of the step.
"""
