"""Rebuild the S7.2 CO₂ table from 19 runs of 500 case scores."""

import csv

import numpy as np

from .artifacts import resource
from .co2 import MODEL_NAMES, SEEDS, TEST_CASES
from .co2.metrics import METRICS

SOURCE = resource("source_data/pod512/co2/cases.csv")

# Printed means and sample standard deviations in METRICS order.
# U-FNO has a single released model pair and no seed dispersion.
EXPECTED = {
    "fno": ((0.01587, 0.01119, 0.97216, 0.98308), (0.00478, 0.00051, 0.00547, 0.00215)),
    "ufno": ((0.01633, 0.00679, 0.98161, 0.99159), None),
    "unet": ((0.01292, 0.00638, 0.98285, 0.99397), (0.00042, 0.00062, 0.00070, 0.00064)),
    "pod_deeponet512": ((0.02165, 0.03583, 0.94981, 0.87469), (0.00038, 0.00148, 0.00075, 0.01801)),
    "mionet": ((0.02821, 0.01391, 0.94588, 0.97618), (0.00122, 0.00065, 0.00098, 0.00133)),
    "podmix512_p1": ((0.01146, 0.00560, 0.98902, 0.99624), (0.00006, 0.00031, 0.00029, 0.00013)),
    "podmix1024_p1": ((0.00919, 0.00580, 0.99157, 0.99579), (0.00008, 0.00028, 0.00027, 0.00079)),
}


def table():
    """Average cases within each run before computing statistics across seeds."""
    result = {}
    with SOURCE.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        if next(rows, None) != ["model", "seed", "case", *METRICS]:
            raise ValueError("Invalid CO2 case data header")
        for model in MODEL_NAMES:
            seeds = ("",) if model == "ufno" else SEEDS
            scores = np.empty((len(seeds), TEST_CASES, len(METRICS)))
            for run, seed in enumerate(seeds):
                for case in range(TEST_CASES):
                    row = next(rows, [])
                    if len(row) != 3 + len(METRICS) or row[:3] != [model, str(seed), str(case)]:
                        raise ValueError(f"Expected CO2 scores for {model}, seed {seed}, case {case}")
                    scores[run, case] = row[3:]
            if not np.isfinite(scores).all() or (scores < 0).any() or (scores[:, :, 2:] > 1).any():
                raise ValueError(f"Invalid CO2 scores for {model}")
            means = scores.mean(axis=1)
            result[model] = (means.mean(axis=0), means.std(axis=0, ddof=1) if len(seeds) > 1 else None)
        if next(rows, None) is not None:
            raise ValueError("Unexpected extra CO2 case data")
    return result


def checks():
    """Yield 28 means and 24 seed standard deviations at the table precision."""
    for model, (means, sd) in table().items():
        expected_mean, expected_sd = EXPECTED[model]
        for index, metric in enumerate(METRICS):
            name = f"CO2 {MODEL_NAMES[model]} {metric}"
            yield f"{name} mean", round(float(means[index]), 5), expected_mean[index]
            if sd is not None:
                yield f"{name} seed SD", round(float(sd[index]), 5), expected_sd[index]
