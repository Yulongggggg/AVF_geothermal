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
    return costs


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

    def means(group, metrics):
        return {m: data[group][m].mean() for m in metrics}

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
    channels.append("logk_rmse")
    yield "monitoring_channels prior", means("prior", channels), 3
    for family in FAMILIES:
        for n in (5, 9, 17):
            large, small = data[f"{family}_opt33"], data[f"{family}_opt{n}"]
            diff = {m: (large[m] - small[m]).mean() for m in paired}
            yield f"monitoring_paired {family} 33-{n}", diff, 2
        for suffix in ("_T", "_p", "_k", "_Tp", "_Tk", "_pk", ""):
            group = f"{family}_opt9{suffix}"
            yield f"monitoring_channels {group}", means(group, channels), 3


def _forward_times():
    """Use paired timings only where all 21 FE steps through year 4.02 were recorded."""
    records = _records("forward_times.csv", "case_id")
    pairs = [r for r in records.values() if int(r["steps"]) == int(r["recorded_timings"]) == 21]
    if len(records) != 108 or len(pairs) != 102:
        raise ValueError("Expected 102 complete timing pairs among 108 realizations")
    fe = np.array([float(r["FE_s"]) for r in pairs])
    repeats = np.array([[float(r[f"rep{i}"]) for i in range(1, 6)] for r in pairs])
    if not np.all(np.isfinite(repeats) & (repeats > 0)) or not np.all(np.isfinite(fe) & (fe > 0)):
        raise ValueError("Invalid forward time")
    geo = repeats.mean(axis=1)
    if not np.allclose(geo, [float(r["GeoUNO_s"]) for r in pairs], rtol=1e-9, atol=0):
        raise ValueError("Inconsistent GeoUNO timing averages")
    return fe, geo


def _monitoring_checks(data):
    """Check Figure 6 ratios and the fraction of improvement at the first cutoff."""
    def ratio(group, metric):
        x = metric + "_rmse"
        return (data[group][x] / data["prior"][x]).mean()

    for suffix, t, p in (("_p", 0.894, 0.132), ("_Tp", 0.761, 0.147), ("_T", 0.784, 1.857)):
        group = "multiwell_opt9" + suffix
        yield f"{group} T ratio", round(float(ratio(group, "temperature_field")), 3), t
        yield f"{group} p ratio", round(float(ratio(group, "pressure_field")), 3), p
    for family, k, joint, tk, pressure, diff in (
        ("multiwell", 0.828, 0.807, 0.684, 0.122, 0.031),
        ("vertical", 0.858, 0.868, 0.517, 0.198, 0.022),
        ("inclined", 0.817, 0.810, 0.533, 0.142, 0.011),
    ):
        group = family + "_opt9"
        yield f"{group}_k logk ratio", round(float(ratio(group + "_k", "logk")), 3), k
        yield f"{group} logk ratio", round(float(ratio(group, "logk")), 3), joint
        yield f"{group}_Tk p ratio", round(float(ratio(group + "_Tk", "pressure_field")), 3), tk
        yield f"{group} p ratio", round(float(ratio(group, "pressure_field")), 3), pressure
        reduction = ratio(group + "_Tk", "temperature_field") - ratio(group, "temperature_field")
        yield f"{group} T ratio reduction", round(float(reduction), 3), diff
    for group, target in (("inclined_opt9_T", 0.748), ("vertical_opt9_T", 0.920)):
        yield f"{group} T ratio", round(float(ratio(group, "temperature_field")), 3), target
    for ch, target in (("temperature", 50), ("pressure", 94)):
        metric = ch + "_field_rmse"
        start = data["static_prior"][metric].mean()
        short, full = (data[group][metric].mean() for group in (PRIMARY + "_end4", PRIMARY))
        yield f"{ch} first-year share of improvement (%)", round(float(100 * (start - short) / (start - full))), target


def checks():
    """Yield (label, rounded estimate, printed reference) with numeric scalar values."""
    data = forecasts()
    costs = _inference()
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
    yield "Abstract nine-location near-producer RMSE reduction (%)", round(pct), 39
    for metric, target in zip(("temperature_field_rmse", "pressure_field_rmse", near), (10.051, 0.769, 4.143)):
        yield f"multiwell_space9 {metric}", round(float(space[metric].mean()), 3), target
    for group, target in (("multiwell_opt9_T", 13), ("multiwell_opt9", 23)):
        wins = data[group]["pressure_field_rmse"] < data["prior"]["pressure_field_rmse"]
        yield f"{group} pressure wins over prior", int(wins.sum()), target

    yield from _monitoring_checks(data)
    fe, geo = _forward_times()
    count = float(costs["esmda"]["evaluations"].mean())
    yield "Paired forward realizations", len(fe), 102
    yield "FE mean solver seconds", round(float(fe.mean()), 2), 194.24
    yield "FE SD solver seconds", round(float(fe.std(ddof=1)), 2), 20.41
    yield "GeoUNO mean forward seconds", round(float(geo.mean()), 4), 0.2529
    yield "GeoUNO SD forward seconds", round(float(geo.std(ddof=1)), 4), 0.0080
    yield "FE projected hours", round(float(fe.mean()) * count / 3600, 1), 110.5
    yield "GeoUNO projected minutes", round(float(geo.mean()) * count / 60, 1), 8.6
    yield "Forward time ratio FE / GeoUNO", round(float(fe.mean() / geo.mean())), 768
    elapsed = float(costs["esmda"]["seconds"].mean())
    yield "ES-MDA minutes", round(elapsed / 60, 1), 16.6
    yield "MAP minutes", round(float(costs["map"]["seconds"].mean()) / 60, 1), 10.1
    yield "NUTS summed chain hours", round(float(costs["nuts"]["seconds"].mean()) / 3600, 1), 127.1
