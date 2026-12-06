"""readings-download: the yearly rainfall CSV files from the data.gov.sg API into bronze.

Modules in flow order:
    fetch_dataset_file: starts the export of one dataset, polls for its link and streams the file to bronze.
    cli: the command line of the step.
"""
