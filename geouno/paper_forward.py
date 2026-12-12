"""Reproduce geothermal forward tables from the December 512-mode evaluations."""

import csv
import json
import math
import statistics as st

from .artifacts import resource

SOURCE = resource("source_data/pod512/forward")
MODELS = {
    "FNO": "fno",
    "U-FNO": "ufno",
    "U-Net": "unet",
    "DeepONet": "deeponet_p512",
    "POD-DeepONet": "pod_deeponet",
    "MIONet": "mionet",
    "MIONet-FNN": "mionet_fnn",
    "GeoUNO": "podmix512_p1",
}
SEEDS = (20260915, 20260916, 20260917)
CHECKPOINT = "8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea"
PAIRED = ("T_paired_rmse", "P_paired_rmse")
RELATIVE = ("T_relative_l2", "P_relative_l2")
NEAR = ("T_nearwell_rmse", "P_nearwell_rmse")
FIELDS = PAIRED + ("T_mean_field_rmse", "P_mean_field_rmse") + RELATIVE + ("T_mean_relative_l2", "P_mean_relative_l2")
PRESSURE = ("P_tail_rmse", "inj_P90_rmse", "prod_P90_rmse")


def _vector(values, length):
    if len(values) != length or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError(f"Expected {length} finite, nonnegative forward scores")
    return values


def _horizons(run, stage):
    """Equal time weights for RMSE. Relative L2 already pools time within each scenario."""
    series = {}
    for key, values in run[stage].items():
        values = _vector(values, 11)
        if key.endswith("_mse"):
            # P90 has one mean squared quantile error across scenarios per time.
            key = key.removesuffix("_mse") + "_rmse"
            values = [math.sqrt(x) for x in values]
        series[key] = (st.mean(values), values[-1])
    if stage == "test198":
        for key, values in run["relative_l2"].items():
            series[key] = _vector(values, 2)
    return {h: {key: values[i] for key, values in series.items()} for i, h in enumerate(("trajectory", "10y"))}


def _summary(values):
    return st.mean(values), st.stdev(values)


def _comparison(cells, model, runs):
    """Keep each seed at full precision through the final mean and sample SD."""
    params = {run["parameters"] for run in runs}
    if len(params) != 1:
        raise ValueError(f"Inconsistent parameter counts for {model}")
    cells[f"Table S16 / {model} / parameters (M)"] = (params.pop() / 1e6,)
    test = [_horizons(run, "test198") for run in runs]
    for key in PAIRED + RELATIVE + NEAR:
        cells[f"Table 1 / {model} / {key}"] = _summary([scores["trajectory"][key] for scores in test])
    for horizon in ("trajectory", "10y"):
        for table, keys in (("S3", FIELDS), ("S5", PRESSURE), ("S16", PAIRED + RELATIVE)):
            for key in keys:
                values = [scores[horizon][key] for scores in test]
                cells[f"Table {table} / {model} / {horizon} / {key}"] = _summary(values)

    if model == "GeoUNO":
        for stage in ("test99", "validation198", "test198"):
            prefix = f"Table S15 / GeoUNO / {stage}"
            results = test if stage == "test198" else [_horizons(run, stage) for run in runs]
            for horizon in ("trajectory", "10y"):
                for key in PAIRED:
                    values = [scores[horizon][key] for scores in results]
                    for seed, value in zip(SEEDS, values, strict=True):
                        cells[f"{prefix} / {seed} / {horizon} / {key}"] = (value,)
                    cells[f"{prefix} / summary / {horizon} / {key}"] = _summary(values)


def _application(cells, app):
    """Fixed FP32 application run and paired workload timings."""
    if app["seed"] != SEEDS[0] or app["checkpoint_sha256"] != CHECKPOINT:
        raise ValueError("Incorrect GeoUNO application checkpoint")
    for c in "TP":
        field = _vector(app[c]["field_w1"], 11)
        well = _vector(app[c]["well_w1"], app["scenarios"])
        mse = _vector(app[c]["well_p90_mse"], 11)
        cells[f"Table S4 / GeoUNO / trajectory field W1 / {c}"] = (st.mean(field),)
        cells[f"Table S4 / GeoUNO / 10y field W1 / {c}"] = (field[-1],)
        cells[f"Table S4 / GeoUNO / 10y well W1 / {c}"] = (st.median(well),)
        cells[f"Table S4 / GeoUNO / trajectory well P90 RMSE / {c}"] = (st.mean(map(math.sqrt, mse)),)

    times = app["wall_seconds"]
    if len(times) != 108 or any(min(_vector(row, 6)) <= 0 for row in times):
        raise ValueError("Expected 108 paired timings with five GeoUNO repetitions")
    fe = [row[0] for row in times]
    geo = [st.mean(row[1:]) for row in times]
    for name, values in (("FE", fe), ("GeoUNO", geo)):
        cells[f"Table S6 / seconds / {name}"] = _summary(values)
        cells[f"Table S6 / median seconds / {name}"] = (st.median(values),)
        cells[f"Table S6 / total seconds / {name}"] = (math.fsum(values),)
    cells["Table S6 / aggregate time ratio"] = (math.fsum(fe) / math.fsum(geo),)


def _protocol(data, runs):
    epochs = data["validation_epochs"]
    if epochs != [1, *range(11, 199, 11)]:
        raise ValueError("Unexpected validation schedule")
    selected = []
    for run in runs.values():
        scores = _vector(run["validation_scores"], len(epochs))
        selected.append(epochs[scores.index(min(scores))])
    if set(selected) != {187, 198}:
        raise ValueError("Unexpected validation-selected epochs")
    members = data["test_members"]
    tail = data["tail_members"]
    if any(not 0 <= high <= n or n == 0 for high, n in zip(tail, members, strict=True)):
        raise ValueError("Invalid test or high-pressure membership")
    yield "Table 1 / test scenarios", len(members), 618
    yield "Table 1 / realization-scenario pairs", sum(members), 8621
    yield "Table 1 / saved times", len(data["time_seconds"]), 11
    yield "Table S4 / eligible scenarios", sum(n >= 4 for n in members), 532
    yield "Table S5 / threshold MPa", round(data["tail_threshold_MPa"], 3), 49.946
    yield "Table S5 / high-pressure scenarios", sum(n > 0 for n in tail), 229
    yield "Table S5 / high-pressure pairs", sum(tail), 960
    yield "Table S15 / training pairs", data["training_members"], 72939
    yield "Table S15 / validation scenarios", data["validation_scenarios"], 542
    yield "Table S15 / validation pairs", data["validation_members"], 6275
    yield "Table S16 / training runs", len(selected), 24
    yield "Table S16 / selected at epoch 187", selected.count(187), 6
    yield "Table S16 / epoch budget", epochs[-1], 198


def checks():
    """Yield unique (label, computed, reported) triples at each cell's printed precision."""
    data = json.loads((SOURCE / "runs.json").read_text(encoding="utf-8"))
    app = json.loads((SOURCE / "application.json").read_text(encoding="utf-8"))
    runs = {(r["model"], r["seed"]): r for r in data["runs"]}
    if len(runs) != len(data["runs"]) or set(runs) != {(m, s) for m in MODELS for s in SEEDS}:
        raise ValueError("Expected one run per geothermal model and seed")
    if any(r["variant"] != MODELS[m] for (m, _), r in runs.items()):
        raise ValueError("Incorrect geothermal model variant")
    if runs["GeoUNO", SEEDS[0]]["checkpoint_sha256"] != CHECKPOINT or app["scenarios"] != 532:
        raise ValueError("Unexpected GeoUNO checkpoint or evaluation cohort")
    cells = {}
    for model in MODELS:
        _comparison(cells, model, [runs[model, seed] for seed in SEEDS])
    _application(cells, app)
    with (SOURCE / "reported.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["name"]
            values = cells.pop(name, None)
            if values is None or len(values) != 1 + bool(row["sd"]):
                raise ValueError(f"Unexpected or duplicate forward table cell: {name}")
            labels = ((" mean", row["value"]), (" SD", row["sd"])) if row["sd"] else (("", row["value"]),)
            for value, (suffix, printed) in zip(values, labels, strict=True):
                decimals = len(printed.partition(".")[2])
                yield name + suffix, round(value, decimals), float(printed)
    if cells:
        raise ValueError(f"Missing forward table cell: {next(iter(cells))}")
    yield from _protocol(data, runs)
