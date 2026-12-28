"""Replay domains are part of the sampling protocol. Preserve them across code releases."""
def domain(number):
    return f"v{number}"


ROBUSTNESS = domain(1)
GENERALIZATION = domain(2)
SERVING = domain(3)
NEW_TASKS = domain(4)
SCALABILITY = domain(5)
TRANSFER = NEW_TASKS + "_"
VEHICLE_ORDER = SCALABILITY + "_car_order:"
BURST_ORDER = SCALABILITY + "_burst_ord:"
BURST_WINDOW = SCALABILITY + "_burst_win:"
STREAM = SCALABILITY + "_stream:"
OFFSET = SCALABILITY + "_off:"
QUERY = SERVING + "_q:"
SELECTION = SERVING + "_sel:"
ARRIVAL = SERVING + "_arr:"
POISSON = SERVING + "_poisson:"
OUTAGE = "vldb_" + ROBUSTNESS + ":"
INVALID_CODES = ROBUSTNESS + "b_sentinel"
TRUNCATION = ROBUSTNESS + "b_partial_cell"
RANKING = domain(10) + "-c-boundary:"
MONITOR = domain(11) + "-monitor:"
PILOT = domain(11) + "-pilot:"
PERMUTATION = GENERALIZATION + "a_perm"
WIDE = GENERALIZATION + "a_wide"
REINDEX = GENERALIZATION + "a"
CONFIG = GENERALIZATION + "b"
DIAGNOSTIC = GENERALIZATION + "b_diag"
TRAINING_ORDER = "shared-source-" + domain(1) + ":"
DIAGNOSTIC_ORDER = "shared-diagnostic-" + domain(1) + ":"
CALIBRATION_ORDER = "calibration_source_tuning_" + domain(1)
