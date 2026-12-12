"""Recompute podmix512_p1 inverse and monitoring results from reservoir-level data.

The reference numbers are printed values. All computations use unrounded errors
and equal reservoir weights. The two near-well supports are spatial subsets of
the reservoir grid. Widths describe the propagated block averages instead.
"""

import csv
import json

import numpy as np

from .artifacts import resource
from .monitoring import FAMILIES, configurations

SOURCE = resource("source_data/pod512/inverse")
CASES = tuple(f"test_{i:02d}" for i in range(1, 25))
PRIMARY = "multiwell_opt17"
CHANNELS = ("temperature", "pressure")
SUPPORTS = ("logk", "temperature_field", "pressure_field", "temperature_nearwell", "pressure_nearwell")
METRICS = ("rmse", "mae", "rel_l2")
WIDTHS = ("temperature_width90", "pressure_width90")
SPATIAL = tuple(f"{support}_{metric}" for support in SUPPORTS for metric in METRICS)


def _records(filename, key):
    records = {}
    with (SOURCE / filename).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name = row.pop(key)
            if name in records:
                raise ValueError(f"Duplicate {key} in {filename}: {name}")
            records[name] = row
    return records


def forecasts():
    """Return each metric in registered case order, including the six-case noise subsets."""
    records = _records("forecasts.csv", "task")
    groups = {}

    def collect(group, pattern, cases=CASES):
        rows = [records.pop(pattern.format(case)) for case in cases]
        metrics = SPATIAL if group == "map" else SPATIAL + WIDTHS
        values = {m: np.array([float(row[m]) for row in rows]) for m in metrics}
        if any(not np.isfinite(v).all() or (v < 0).any() for v in values.values()):
            raise ValueError(f"Invalid forecast scores for {group}")
        if group == "map" and any(row[m] for row in rows for m in WIDTHS):
            raise ValueError("MAP has no ensemble intervals")
        groups[group] = values

    for method in ("prior", "static_prior"):
        collect(method, method + "/{}")
    for method in ("map", "nuts"):
        collect(method, PRIMARY + "/{}/" + method)
    for config in configurations():
        name = config["key"]
        method = "esmda" if config["channels"] else "static"
        collect(name, name + "/{}/" + method, CASES[:config.get("test_limit")])
    if records:
        raise ValueError(f"Unexpected forecast task: {next(iter(records))}")
    return groups


def _inference():
    records = _records("inference.csv", "case")
    if set(records) != set(CASES):
        raise ValueError("Expected all 24 inference cases")

    def column(name):
        values = np.array([float(records[case][name]) for case in CASES])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid inference data for {name}")
        return values

    costs = {}
    for method in ("map", "esmda", "nuts"):
        costs[method] = {}
        for metric in ("seconds", "evaluations"):
            if method == "nuts":
                values = sum(column(f"nuts_{i}_{metric}") for i in range(4))
            else:
                values = column(f"{method}_{metric}")
            costs[method][metric] = values
    failed = [case for case in CASES if records[case]["convergence_pass"] == "False"]
    if failed != ["test_04"]:
        raise ValueError("Unexpected NUTS convergence flags")
    return costs, column("rank_rhat_max")


def _summary(columns):
    """Interleave reservoir means and sample standard deviations in printed order."""
    return {f"{name} {stat}": value for name, x in columns.items()
            for stat, value in (("mean", x.mean()), ("sd", x.std(ddof=1)))}


def _table_rows(data, costs):
    for method in ("prior", "static_prior", "map", "esmda", "nuts"):
        scores = data[PRIMARY if method == "esmda" else method]
        for metric in METRICS:
            row = _summary({s: scores[f"{s}_{metric}"] for s in SUPPORTS})
            if metric == "rmse":
                yield f"Table 2 {method}", row, 3
            yield f"hm_metrics {method} {metric}", row, 3
        if method != "map":
            yield f"inverse_well_scores {method}", _summary({m: scores[m] for m in WIDTHS}), 3
    for method, cost in costs.items():
        yield f"inference_cost {method}", _summary(cost), 0

    def means(group, metrics, limit=None):
        return {m: data[group][m][:limit].mean() for m in metrics}

    for ch in CHANNELS:
        metrics = [f"{ch}_field_{m}" for m in METRICS] + [
            f"{ch}_nearwell_rmse", f"{ch}_nearwell_mae", f"{ch}_width90"]
        budgets = [f"{family}_opt{n}" for family in FAMILIES for n in (5, 17, 33)]
        for group in ("prior", *budgets, "multiwell_space17"):
            yield f"monitoring_budget {ch} {group}", means(group, metrics), 3
        for group in ("prior", PRIMARY + "_end4", PRIMARY + "_end5", PRIMARY):
            yield f"monitoring_horizon {ch} {group}", means(group, metrics), 3

    paired = ("temperature_field_rmse", "temperature_field_mae", "temperature_field_rel_l2",
              "temperature_width90", "temperature_nearwell_rmse", "temperature_nearwell_mae")
    channels = [f"{ch}_{m}" for ch in CHANNELS for m in ("field_rmse", "nearwell_rmse", "nearwell_mae", "width90")]
    yield "monitoring_channels prior", means("prior", channels), 3
    for family in FAMILIES:
        for n in (5, 9, 17):
            large, small = data[f"{family}_opt33"], data[f"{family}_opt{n}"]
            diff = {m: (large[m] - small[m]).mean() for m in paired}
            yield f"monitoring_paired {family} 33-{n}", diff, 2
        for suffix in ("_T", "_p", "_k", "_Tp", "_Tk", "_pk", ""):
            group = f"{family}_opt9{suffix}"
            yield f"monitoring_channels {group}", means(group, channels), 3

    noise = [f"{ch}_field_{m}" for ch in CHANNELS for m in METRICS]
    noise += ["temperature_nearwell_rmse", "temperature_nearwell_mae", "temperature_width90"]
    for suffix in ("_Tk_noise0.2", "_Tpk_noise0.2", "_Tk", "", "_Tk_noise2", "_Tpk_noise2", "_pk"):
        group = "multiwell_opt9" + suffix
        yield f"monitoring_noise {group}", means(group, noise, limit=6), 3


def checks():
    """Yield (label, rounded estimate, printed reference) with numeric scalar values."""
    data = forecasts()
    costs, rhat = _inference()
    expected = json.loads((SOURCE / "expected.json").read_text(encoding="utf-8"))
    for name, row, digits in _table_rows(data, costs):
        for (metric, value), target in zip(row.items(), expected.pop(name), strict=True):
            yield f"{name} {metric}", round(float(value), digits), target
    if expected:
        raise ValueError(f"Unused inverse table row: {next(iter(expected))}")

    # Reductions use ratios of unrounded means. Figure ratios are formed per reservoir.
    for ch, abstract, text in (("pressure", 97, 96.7), ("temperature", 45, 45.5)):
        metric = ch + "_field_rmse"
        pct = float(100 * (1 - data[PRIMARY][metric].mean() / data["prior"][metric].mean()))
        yield f"Abstract {ch} field RMSE reduction (%)", round(pct), abstract
        yield f"ES-MDA {ch} field RMSE reduction (%)", round(pct, 1), text
    guided, space = data["multiwell_opt9"], data["multiwell_space9"]
    near = "temperature_nearwell_rmse"
    pct = float(100 * (1 - guided[near].mean() / space[near].mean()))
    yield "Abstract nine-site near-producer RMSE reduction (%)", round(pct), 39
    for metric, target in zip(("temperature_field_rmse", "pressure_field_rmse", near), (10.051, 0.769, 4.143)):
        yield f"multiwell_space9 {metric}", round(float(space[metric].mean()), 3), target
    for group, target in (("multiwell_opt9_T", 13), ("multiwell_opt9", 23)):
        wins = data[group]["pressure_field_rmse"] < data["prior"]["pressure_field_rmse"]
        yield f"{group} pressure wins over prior", int(wins.sum()), target

    # The failed diagnostic remains in the 24-case table and all timing calculations.
    yield "NUTS maximum rank R-hat", round(float(rhat.max()), 3), 1.433
    workload = _records("fe_workload.csv", "run")
    if set(workload) != {str(i) for i in range(1, 109)}:
        raise ValueError("Expected 108 FE timing records")
    solver = float(np.mean([float(r["solver_seconds"]) for r in workload.values()]))
    projection = solver * float(costs["esmda"]["evaluations"].mean())
    elapsed = float(costs["esmda"]["seconds"].mean())
    yield "FE mean solver seconds", round(solver, 2), 191.38
    yield "FE projected hours", round(projection / 3600, 1), 108.9
    yield "FE projected time / ES-MDA time", round(projection / elapsed), 393
    yield "ES-MDA minutes", round(elapsed / 60, 1), 16.6
    yield "MAP minutes", round(float(costs["map"]["seconds"].mean()) / 60, 1), 10.1
    yield "NUTS summed chain hours", round(float(costs["nuts"]["seconds"].mean()) / 3600, 1), 127.1
