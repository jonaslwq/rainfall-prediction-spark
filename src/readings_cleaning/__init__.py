"""readings-cleaning: bronze CSV files to the 5-minute grid in silver.

Modules in flow order:
    read_bronze_readings: finds the bronze files, reads them as text and parses the columns.
    build_slot_grid: keeps one reading per station-slot and reindexes each station-year on a full grid.
    flag_faulty_gauges: flags faulty station-days and lists blocked station-weeks.
    cli: the command line of the step.
"""
