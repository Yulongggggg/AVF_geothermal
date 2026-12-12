"""Training restarts retain evaluated checkpoints and reject changed input data."""

import importlib
import json

import pytest
import torch

from geouno.baselines import protocol, train
from geouno.training.data import FieldPairs
from geouno.training.synthetic import make_synthetic_pack


@pytest.fixture
def frozen_inputs(tmp_path, monkeypatch):
    pack = make_synthetic_pack(tmp_path / "pack", train=1, val=1, members=1)
    bank, reference = tmp_path / "bank.pt", tmp_path / "reference.json"
    bank.write_bytes(b"fixed bank")
    monkeypatch.setattr(protocol, "read_bank", lambda *a: None)
    reference.write_text("{}")
    for name, value in dict(PACK=pack, BANK=bank, OUT=tmp_path / "run", REFERENCE=reference).items():
        monkeypatch.setattr(protocol, name, value)
    return dict(
        basis_sha256=bank,
        reference_sha256=reference,
        stats_sha256=pack / "stats.json",
        meta_sha256=pack / "meta.csv",
        times_sha256=pack / "_ref_times.npy",
    )


def freeze():
    return protocol.freeze("geouno", 20260915, True, "cpu")


def test_unchanged_frozen_inputs_can_resume(frozen_inputs):
    folder, digest = freeze()
    assert freeze() == (folder, digest)
    original = protocol.read(folder / "protocol.json")
    assert "inputs.py" in original["sources_sha256"]
    assert original["recipe"]["variant"] == "podmix512_p1"
    assert original["recipe"]["epochs"] == 198


@pytest.mark.parametrize("key", ["basis_sha256", "reference_sha256", "stats_sha256", "meta_sha256", "times_sha256"])
def test_freeze_rejects_changed_input_file(frozen_inputs, key):
    freeze()
    frozen_inputs[key].write_bytes(b"changed")
    with pytest.raises(ValueError, match=key):
        freeze()


def test_freeze_rejects_changed_batch_size(frozen_inputs, monkeypatch):
    freeze()
    monkeypatch.setattr(protocol, "BATCH_SCENARIOS", 1)
    with pytest.raises(ValueError, match="recipe"):
        freeze()


def test_resume_retains_optimizer_and_best_candidate(tmp_path, monkeypatch):
    pack = make_synthetic_pack(tmp_path / "pack", train=1, val=1, members=1, test=1)
    args = ["--pack", str(pack), "--out", str(tmp_path), "--model", "unet", "--smoke", "--cpu"]
    out = tmp_path / "smoke/unet_s20260915"

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))
            self.config = {}
            self.scales, self.pressure_residual_scale = [1.0, 1.0], 1.0

        def forward(self, field, scalar):
            return self.weight.expand(len(field), 2, 160, 128)

    validation = iter([1.0, 0.5, 0.9])

    def validate(*args, **kwargs):
        value = next(validation)
        return dict(summary={k: dict(T_rmse=value, P_rmse=value) for k in ("10", "all_evaluated_times")})

    calls = []

    def interrupt(state, path):
        if path.name == "last.pt":
            calls.append(int(state["optimizer"]["state"][0]["step"]))
        protocol.atomic_checkpoint(state, path)
        if calls == [1]:
            raise InterruptedError

    full = importlib.import_module("geouno.baselines.evaluate")
    monkeypatch.setattr(full, "evaluate", lambda *a: None)
    monkeypatch.setattr(train, "build", lambda *a: TinyModel())
    monkeypatch.setattr(train, "evaluate", validate)
    monkeypatch.setattr(train, "atomic_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        train.main(args)
    best = protocol.sha(out / "best.pt")
    train.main(args)
    assert calls == [1, 2]
    assert protocol.sha(out / "best.pt") == best
    assert protocol.read(out / "complete.json")["selected_epoch"] == 0
    last = torch.load(out / "last.pt", weights_only=True)
    assert last["best"] == 0.5
    assert [r["lr"] for r in last["history"]] == [protocol.learning_rate(i) for i in range(2)]


@pytest.fixture
def evaluation_cache(tmp_path, monkeypatch):
    module = importlib.import_module("geouno.training.evaluate")
    pack = make_synthetic_pack(tmp_path / "pack", train=1, val=1, members=2)
    monkeypatch.setattr(protocol, "PACK", pack)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"cache identity fixture")
    data = FieldPairs(pack, "val", scenario_limit=2, member_limit=2, seed=20260913)
    identity = module.evaluation_identity(checkpoint, data, "val", True, True, "cpu")
    result = dict(
        status="complete",
        checkpoint_sha256=module.sha(checkpoint),
        smoke=True,
        evaluation_identity=identity,
        records=[],
        summary={},
    )
    monkeypatch.setattr(module, "load", lambda *a, **k: pytest.fail("Cache validation must precede model loading"))
    return module, checkpoint, tmp_path, result


def test_evaluation_reuses_matching_complete_cache(evaluation_cache):
    module, checkpoint, folder, result = evaluation_cache
    (folder / "val.json").write_text(json.dumps(result))
    assert module.evaluate(checkpoint, "val", folder, "cpu", smoke=True) == result


def test_fresh_evaluation_writes_and_reuses_complete_and_partial_identity(evaluation_cache, monkeypatch):
    module, checkpoint, folder, _ = evaluation_cache

    class ZeroFields(torch.nn.Module):
        def forward(self, field, scalar):
            return field.new_zeros((len(field), 2, 160, 128))

    monkeypatch.setattr(module, "load", lambda _: ZeroFields())
    monkeypatch.setattr(
        module,
        "load_scope",
        lambda: {row: dict(high_pressure_training_p90=False, above_generator_envelope=False) for row in range(6)},
    )
    result = module.evaluate(checkpoint, "val", folder, "cpu", smoke=True)
    assert result["scenario_count"] == 1 and result["actual_members"] == 2
    assert result["summary"]["10"]["T_paired_rmse"]["mean"] > 0
    partial = json.loads((folder / "val.partial.json").read_text())
    assert partial["evaluation_identity"] == result["evaluation_identity"]
    (folder / "val.json").unlink()
    resumed = module.evaluate(checkpoint, "val", folder, "cpu", smoke=True)
    assert resumed == result
    monkeypatch.setattr(module, "load", lambda _: pytest.fail("Matching completed evaluation must be reused"))
    assert module.evaluate(checkpoint, "val", folder, "cpu", smoke=True) == result


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("change", ["precision", "smoke", "split", "selection", "meta", "stats", "source", "legacy"])
def test_evaluation_rejects_stale_complete_and_partial_caches(evaluation_cache, partial, change):
    module, checkpoint, folder, result = evaluation_cache
    identity = result["evaluation_identity"]
    if change == "precision":
        identity["fp32"] = False
    elif change == "smoke":
        identity["smoke"] = False
    elif change == "split":
        identity["split"] = "train"
    elif change == "selection":
        identity["selection_sha256"] = "changed"
    elif change in ("meta", "stats"):
        name = "meta.csv" if change == "meta" else "stats.json"
        identity["data_sha256"][name] = "changed"
    elif change == "source":
        identity["sources_sha256"]["inputs.py"] = "changed"
    else:
        del result["evaluation_identity"]
    path = folder / ("val.partial.json" if partial else "val.json")
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="different or missing"):
        module.evaluate(checkpoint, "val", folder, "cpu", smoke=True)
