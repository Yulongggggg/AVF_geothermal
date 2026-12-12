# CO₂ storage benchmark

Supplementary Section S7.2 evaluates gas saturation and pressure build-up on the
[Wen et al. U-FNO dataset](https://github.com/gegewen/ufno/blob/8315fd7b5bd75282b7efe42ee6b8de86543d13cc/README.md).
Each test case has 24 snapshots on a 96 × 200 radial–vertical grid. GeoUNO uses
CO₂-specific weights and POD functions. The geothermal application checkpoint
cannot be used for this task.

## Recompute the table offline

The bundled [case scores](../geouno/resources/source_data/pod512/co2/cases.csv)
contain 9,500 rows. Each row identifies the model, seed and zero-based test case
and gives four dimensionless scores. The seed is blank for the official U-FNO
pair. The following check needs no model files or upstream data.

```bash
python - <<'PY'
from geouno.paper_co2 import checks

values = list(checks())
assert len(values) == 52
for name, computed, expected in values:
    assert computed == expected, (name, computed, expected)
    print(f"{name}  {computed:.5f}")
PY
```

| Model | MPE ↓ | MRE ↓ | Plume R² ↑ | Pressure R² ↑ |
|---|---:|---:|---:|---:|
| FNO | 0.01587 ± 0.00478 | 0.01119 ± 0.00051 | 0.97216 ± 0.00547 | 0.98308 ± 0.00215 |
| U-FNO | 0.01633 | 0.00679 | 0.98161 | 0.99159 |
| U-Net | 0.01292 ± 0.00042 | 0.00638 ± 0.00062 | 0.98285 ± 0.00070 | 0.99397 ± 0.00064 |
| POD-DeepONet (512) | 0.02165 ± 0.00038 | 0.03583 ± 0.00148 | 0.94981 ± 0.00075 | 0.87469 ± 0.01801 |
| MIONet | 0.02821 ± 0.00122 | 0.01391 ± 0.00065 | 0.94588 ± 0.00098 | 0.97618 ± 0.00133 |
| GeoUNO (512 POD) | 0.01146 ± 0.00006 | **0.00560 ± 0.00031** | 0.98902 ± 0.00029 | **0.99624 ± 0.00013** |
| GeoUNO (1,024 POD) | **0.00919 ± 0.00008** | 0.00580 ± 0.00028 | **0.99157 ± 0.00027** | 0.99579 ± 0.00079 |

Each run gives all 500 cases equal weight. For the six locally trained models,
the table reports the mean and sample standard deviation of the three run means
(seeds 20261003, 20261004 and 20261005). U-FNO has one result from two
pretrained networks, one per field. Bold entries use the best unrounded mean.

## Score a trajectory

[`case_metrics`](../geouno/co2/metrics.py) takes matching reference and prediction
arrays shaped `(24, 2, 96, 200)` and a spatial mask `(96, 200)`. Channel 0 is
gas saturation and channel 1 is pressure build-up. The mask selects cells with
nonzero horizontal permeability. Each active cell has equal weight. Predictions
remain unclipped.

- **MPE** uses a separate plume at each time. Include any active cell with
  reference saturation above 0.001 or absolute predicted saturation above 0.001.
  Average the absolute saturation errors in that plume, then average the 24
  time means equally.
- **MRE** divides the mean absolute pressure error over active cells and times
  by the difference between the largest and smallest reference pressures over
  that entire case.
- **Plume R²** squares the Pearson correlation between reference and predicted
  saturations across all selected plume cells and times in the case.
- **Pressure R²** uses the same correlation calculation over all active cells
  and times for pressure.

Both pressure scores are invariant to applying the same positive scale and
offset to both arrays. Reductions use float64. The local model scores use
predictions archived as float16 after CUDA BF16 autocast. The official pair
uses float32. Scores from a fresh forward pass can vary with hardware.

## Evaluate the official U-FNO pair

Obtain the [test data](https://drive.google.com/drive/folders/1fZQfMn_vsjKUXAfRV0q_gswtl8JEkVGo),
[pretrained models](https://drive.google.com/drive/folders/1eHTGITZUM55NokoWqaPSzLRoJMIoJQoD)
and [original ufno.py](https://github.com/gegewen/ufno/blob/8315fd7b5bd75282b7efe42ee6b8de86543d13cc/ufno.py)
from the provider. See [third-party terms](../THIRD_PARTY.md#co₂-benchmark).
The benchmark source data omit upstream inputs, reference fields, code and weights.

Place `sg_test_a.pt`, `sg_test_u.pt`, `dP_test_a.pt` and `dP_test_u.pt` in
`data/ufno/raw`. Place `sg_UFNO_4500_trained.pt` and `dP_UFNO_4500_trained.pt`
in `data/ufno/weights`. Save the exact upstream source file as `data/ufno/ufno.py`.
The following command uses PyTorch's restricted loader with class mappings
(tested with PyTorch 2.8).

```bash
python -m geouno.co2.official \
  --raw data/ufno/raw --weights data/ufno/weights --source data/ufno/ufno.py \
  --out runs/co2/ufno.json --device cuda
```

The adapter verifies the SHA-256 hashes of the source and both models. It
preserves their stored module modes and feeds one complete case per call,
so BatchNorm uses that case's statistics. Dropout is zero. Gradients are
disabled and the adapter checks that every parameter is unchanged after
inference. U-FNO requires no retraining. Add `--smoke --device cpu` in place
of `--device cuda` for a one-case CPU check.

## Reproduce the six local runs per seed

The split contains 4,500 training cases, 500 validation cases and 500 test
cases. Obtain `sg_<split>_a.pt`, `sg_<split>_u.pt` and `dP_<split>_u.pt`
for `train`, `val` and `test`. The original training and validation pressure
targets already use normalized units. Preparation converts the test pressure
from bar once using `(Δp − 4.172939172019009) / 18.772821433027488`.
For an already normalized test tensor, use `--test-pressure-units normalized`.

```bash
python -m geouno.co2.prepare --raw data/ufno/raw --out data/ufno/prepared --pod

python -m geouno.co2.train \
  --prepared data/ufno/prepared --out runs/co2 \
  --model podmix512_p1 --seed 20261003 --device cuda

python -m geouno.co2.evaluate \
  --prepared data/ufno/prepared \
  --checkpoint runs/co2/formal_e198/podmix512_p1_s20261003/best.pt \
  --out runs/co2/podmix512_p1_s20261003.json --device cuda
```

The six choices are `fno`, `unet`, `pod_deeponet512`, `mionet`, `podmix512_p1`
and `podmix1024_p1`. Preparation fits a 1,024-mode bank from two training
snapshots per case. Both 512-mode models use its leading 512 functions per
field. GeoUNO learns channel weights separately for each POD mode.

Training uses AdamW for 198 epochs with 32 case–time pairs per batch, a base
rate of 0.0003, weight decay of 0.0001 and gradient clipping at 5. A 500-step
linear warm-up multiplies a full-schedule cosine decay to 5% of the base rate.
Each field contributes its mean per-pair masked RMSE divided by its training
scale. The sum of the two scaled, pooled validation RMSEs at zero-based times
5, 12 and 23 selects `best.pt`. The test pass uses all 24 times. The JSON
output contains the four scores for each case and their means.
