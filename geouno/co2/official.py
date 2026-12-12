"""Score the two released U-FNO networks in their original notebook modes."""

import argparse
from collections import OrderedDict
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import TEST_CASES, TIMES
from .data import normalize_pressure
from .metrics import case_metrics, mean_metrics
from .protocol import sha, write

SOURCE_SHA256 = "d03693e031b56713468d236bdbbfb172a546f503200eb9f3ffd2574bc2196007"
WEIGHTS_SHA256 = {
    "sg": "974abda7558862b20dcaedd5bb715d2c92604843737f5d5331f8f2fa4eccd894",
    "dP": "2b4933001085f95814d4e3ce73bc5518ddc7c195d98ec0c719da5135c4752686",
}


def _upstream(path):
    if sha(path) != SOURCE_SHA256:
        raise ValueError("Expected the pinned upstream ufno.py (see docs/CO2.md)")
    spec = importlib.util.spec_from_file_location("ufno", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(module, path, channel):
    if sha(path) != WEIGHTS_SHA256[channel]:
        raise ValueError(f"Unexpected U-FNO {channel} model SHA-256")
    names = ("Net3d", "SimpleBlock3d", "SpectralConv3d", "U_net")
    allowed = [(getattr(module, name), f"__main__.{name}") for name in names]
    allowed.extend(
        [
            nn.LeakyReLU,
            nn.BatchNorm3d,
            nn.Sequential,
            nn.Conv1d,
            nn.Conv3d,
            nn.ConvTranspose3d,
            nn.Dropout,
            nn.Linear,
            OrderedDict,
            set,
        ]
    )
    with torch.serialization.safe_globals(allowed):
        net = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(net, module.Net3d) or not all(layer.training for layer in net.modules()):
        raise ValueError("Unexpected official model or module flags")
    if any(layer.p != 0 for layer in net.modules() if isinstance(layer, nn.Dropout)):
        raise ValueError("Expected zero dropout for official inference")
    return net


@torch.no_grad()
def evaluate_official(raw, weights, source, device, smoke=False):
    """Run one whole case at a time. BatchNorm uses per-case statistics."""
    module = _upstream(source)
    networks, inputs, targets, original = {}, {}, {}, {}
    for channel in WEIGHTS_SHA256:
        net = _load(module, weights / f"{channel}_UFNO_4500_trained.pt", channel)
        original[channel] = [param.detach().clone() for param in net.parameters()]
        networks[channel] = net.to(device)
        inputs[channel] = torch.load(raw / f"{channel}_test_a.pt", map_location="cpu", mmap=True, weights_only=True)
        targets[channel] = torch.load(raw / f"{channel}_test_u.pt", map_location="cpu", mmap=True, weights_only=True)
        shape = (TEST_CASES, 96, 200, TIMES)
        if inputs[channel].shape != (*shape, 12) or targets[channel].shape != shape:
            raise ValueError(f"Unexpected U-FNO {channel} test shapes")

    cases = []
    for case in range(1 if smoke else TEST_CASES):
        mask = inputs["sg"][case, :, :, 0, 0].numpy() != 0
        if not np.array_equal(mask, inputs["dP"][case, :, :, 0, 0].numpy() != 0):
            raise ValueError("U-FNO input masks disagree")
        reference = np.stack([targets["sg"][case].numpy(), normalize_pressure(targets["dP"][case].numpy())])
        prediction = []
        for channel, net in networks.items():
            output = net(inputs[channel][case : case + 1].to(device))
            prediction.append(output.reshape(96, 200, TIMES).cpu().numpy())
        cases.append(case_metrics(np.moveaxis(reference, -1, 0), np.moveaxis(np.stack(prediction), -1, 0), mask))
    for channel, net in networks.items():
        if any(not torch.equal(p.cpu(), q) for p, q in zip(net.parameters(), original[channel], strict=True)):
            raise RuntimeError("U-FNO parameters changed during inference")
    return dict(
        model="ufno",
        seed=None,
        cases=cases,
        summary=mean_metrics(cases),
        smoke=smoke,
        checkpoint_sha256=WEIGHTS_SHA256,
        prediction_dtype="float32",
        parameters_unchanged=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Upstream test tensor directory")
    parser.add_argument("--weights", type=Path, required=True, help="Directory containing both released models")
    parser.add_argument("--source", type=Path, required=True, help="Pinned upstream ufno.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Score the first case only")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = evaluate_official(args.raw, args.weights, args.source, args.device, args.smoke)
    write(args.out, result)
    print(result["summary"])


if __name__ == "__main__":
    main()
