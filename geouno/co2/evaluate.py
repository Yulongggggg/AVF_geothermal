"""Evaluate a local CO₂ model with the four S7.2 test metrics."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import TEST_CASES, TIMES
from .data import Samples
from .metrics import case_metrics, mean_metrics
from .models import load
from .protocol import sha, write


@torch.no_grad()
def evaluate(net, data, device, batch, scales, workers):
    """Use pooled RMSE for checkpoint selection and complete trajectories for test scores."""
    net.eval()
    loader = DataLoader(data, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=device == "cuda")
    validation = data.split == "val"
    squares = torch.zeros(2, device=device)
    cells = torch.zeros((), device=device)
    cases, reference, prediction = [], [], []
    for field, scalar, target, case, time in loader:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = net(field.to(device), scalar.to(device)).float()
        if validation:
            mask = field[:, 1:2].to(device)
            squares += ((pred - target.to(device)).square() * mask).sum((-2, -1)).sum(0)
            cells += mask.sum((-2, -1)).sum()
            continue

        # Local predictions were archived in half precision before scoring.
        stored = pred.half().cpu().numpy()
        for j, (case_id, step) in enumerate(zip(case.tolist(), time.tolist(), strict=True)):
            if case_id != data.cases[len(cases)] or step != len(prediction):
                raise ValueError("Test samples must be in case order with all 24 times")
            prediction.append(stored[j])
            reference.append(target[j].numpy())
            if len(prediction) == TIMES:
                metrics = case_metrics(np.stack(reference), np.stack(prediction), field[j, 1].numpy())
                cases.append(dict(case=case_id, **metrics))
                prediction.clear()
                reference.clear()
    if validation:
        rmse = (squares / cells).sqrt()
        return dict(rmse=rmse.tolist(), rmse_scaled=(rmse / torch.as_tensor(scales, device=device)).tolist())
    if prediction or len(cases) != len(data.cases):
        raise ValueError("Incomplete CO2 test trajectory")
    return dict(samples=len(data), prediction_dtype="float16", cases=cases, summary=mean_metrics(cases))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--out", required=True, help="Output JSON file")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    data = Samples(args.prepared, "test", cases=range(2) if args.smoke else None)
    if not args.smoke and len(data) != TEST_CASES * TIMES:
        raise ValueError("The benchmark test set must contain 500 cases and 24 times")
    net = load(args.checkpoint).to(args.device)
    result = evaluate(net, data, args.device, args.batch, data.scales, args.workers)
    result.update(
        model=net.config["kind"],
        checkpoint_sha256=sha(args.checkpoint),
        stats_sha256=sha(Path(args.prepared) / "stats.json"),
        smoke=args.smoke,
    )
    write(args.out, result)
    print(result["summary"])


if __name__ == "__main__":
    main()
