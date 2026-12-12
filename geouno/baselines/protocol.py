"""Data paths and the shared 198-epoch geothermal comparison recipe."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from ..artifacts import resource
from ..training.pod import BANK_SHA256, read_bank
from .models import POD_MODELS, canonical

FIRST_STAGE = 99
EPOCHS = 198
BATCH_SCENARIOS = 8
PEAK_LR = 3e-4
VALIDATION_TIMES = (4, 7, 10)


SEEDS = (20260915, 20260916, 20260917)
PACK = OUT = BANK = None
REFERENCE = resource("training_final_20261015/reference_validation.json")


def configure(pack, out, reference=None, bank=None):
    global PACK, OUT, REFERENCE, BANK
    PACK, OUT = Path(pack), Path(out)
    BANK = Path(bank) if bank is not None else None
    REFERENCE = Path(reference) if reference else resource("training_final_20261015/reference_validation.json")


def recipe(model, seed):
    return dict(
        variant=canonical(model),
        seed=seed,
        initialization="scratch",
        epochs=EPOCHS,
        first_stage_epochs=FIRST_STAGE,
        batch_scenarios=BATCH_SCENARIOS,
        time_offset=0,
        lr=PEAK_LR,
    )


def learning_rate(epoch):
    """Rate applied before the first step of this zero-based epoch, including the jump at 99."""
    if not 0 <= epoch < EPOCHS:
        raise ValueError("Epoch must be between 0 and 197")
    denominator = FIRST_STAGE if epoch < FIRST_STAGE else EPOCHS
    return PEAK_LR * (0.05 + 0.95 * (1 + math.cos(math.pi * epoch / denominator)) / 2)


def validation_due(epoch):
    return epoch == 0 or (epoch + 1) % 11 == 0


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_checkpoint(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def score(result, reference):
    return float(
        np.mean(
            [
                result["summary"][t][k] / reference["summary"][t][k]
                for t in ("10", "all_evaluated_times")
                for k in ("T_rmse", "P_rmse")
            ]
        )
    )


def file_identity(directory, names):
    """Identify large input arrays without rereading the full simulation corpus."""
    directory = Path(directory).resolve()
    files = {}
    for name in names:
        stat = (directory / name).stat()
        files[name] = dict(bytes=stat.st_size, modified_ns=stat.st_mtime_ns)
    return dict(directory_sha256=hashlib.sha256(str(directory).encode()).hexdigest(), files=files)


def freeze(model, seed, smoke=False, device="cuda"):
    model = canonical(model)
    if model in POD_MODELS and BANK is None:
        raise ValueError(f"{model} requires a training-only POD bank (--bank)")
    package = Path(__file__).resolve().parent.parent
    paths = [package / "common99.py", package / "inputs.py"]
    for sub in ("training", "baselines", "model"):
        paths.extend((package / sub).glob("*.py"))
    bank_hash = sha(BANK) if model in POD_MODELS else None
    meta_hash = sha(PACK / "meta.csv")
    comparison_precision = "BF16 autocast on CUDA" if device == "cuda" else "FP32 on CPU"
    value = dict(
        recipe=recipe(model, seed),
        smoke=smoke,
        device=device,
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        run_epochs=2 if smoke else EPOCHS,
        training_scenarios=6582,
        training_members=72939,
        validation_scenarios=542,
        validation_members=6275,
        test_scenarios=618,
        test_members=8621,
        evaluation_times=1 if smoke else 11,
        validation_times=[10] if smoke else list(VALIDATION_TIMES),
        validation_epochs=[0, 1] if smoke else [ep for ep in range(EPOCHS) if validation_due(ep)],
        selection="Mean of four reference-normalized T and P RMSEs at index 10 and across validation times",
        objective="paired RMSE + 0.2 MMD squared",
        optimizer="AdamW",
        weight_decay=1e-4,
        gradient_clip=5,
        lr_schedule="Cosine to 5% indexed by global epoch with denominators 99 then 198",
        training_precision=comparison_precision,
        evaluation_precision=comparison_precision,
        table_metrics_precision="FP32 RMSE, FP16 predictions for relative L2 and near-well errors",
        table_inference_batch_size=16,
        reference_sha256=sha(REFERENCE),
        basis_sha256=bank_hash,
        released_bank=bank_hash == BANK_SHA256 if bank_hash else None,
        pod_modes_per_field=512 if model in POD_MODELS else None,
        stats_sha256=sha(PACK / "stats.json"),
        meta_sha256=meta_hash,
        times_sha256=sha(PACK / "_ref_times.npy"),
        pressure_scope_sha256=sha(resource("training_final_20261015/pressure_scope.json.gz")),
        pack_arrays=file_identity(PACK, ("real.npy", "fields.npy", "scal.npy")),
        sources_sha256={p.relative_to(package).as_posix(): sha(p) for p in sorted(paths)},
    )
    directory = OUT / ("smoke" if smoke else "formal") / f"{model}_s{seed}"
    target = directory / "protocol.json"
    if target.exists():
        old = read(target)
        changed = [key for key in sorted(set(old) | set(value)) if old.get(key) != value.get(key)]
        if changed:
            raise ValueError("Training inputs or protocol changed: " + ", ".join(changed))
    if not smoke:
        corpus = read(resource("training_final_20261015/corpus_manifest.json"))["files"]
        for name, key in (
            ("meta.csv", "meta_sha256"),
            ("stats.json", "stats_sha256"),
            ("_ref_times.npy", "times_sha256"),
        ):
            if value[key] != corpus[name]["sha256"]:
                raise ValueError(f"{name} differs from the reference FE corpus")
    if model in POD_MODELS:
        read_bank(BANK, None if smoke else meta_hash)
    if not target.exists():
        write(target, value)
    return directory, sha(target)
