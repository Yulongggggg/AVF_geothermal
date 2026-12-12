# Geothermal training and evaluation

GeoUNO and seven baselines share a 198-epoch budget. Each model starts with randomly initialized
neural weights. Run each with seeds `20260915`, `20260916` and `20260917`. The comparison reports
the mean and sample standard deviation of the three results. The source checkpoint for the application model is
GeoUNO seed `20260915`, selected at epoch 198 (zero-based index 197), with SHA-256
`8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea`.
The [release manifest](../geouno/resources/release_manifest.json) records this digest as
`source_checkpoint_sha256`. Verify the downloaded file against the asset's own `sha256` entry.

## Inputs

Supply the packed FE corpus described in [DATA.md](DATA.md). The commands below assume it is
in `fe-pack`. The comparison requires `meta.csv`, `stats.json`, `_ref_times.npy`, `real.npy`,
`scal.npy` and `fields.npy`. Check the array digests against the corpus manifest before starting.
The training code verifies metadata, statistics and the time grid. It records file sizes and
modification times for the large arrays to detect changes on resume. The pressure subsets use
the supplied corpus row numbering.

GeoUNO and POD-DeepONet use the same training-only bank. The released file has SHA-256
`296b9975a490526b30840e45c01abe5c256d2af6e0fa7f60fa14fa6206d7a997`.

```bash
geouno download --group training
bank=artifacts/training/pod_bank_296b9975.pt
```

Adjust `bank` for a different download directory. Both models use the first **512 fixed modes
per field** from a 1,024-mode fit and retain the mean shapes. A fresh fit with rank 512 would
change the randomized subspace. To refit the bank from the complete corpus, run

```bash
python -m geouno.training.pod --pack fe-pack --out runs/basis --rank 1024
```

This writes `runs/basis/bank.pt`. The fit uses 13,164 snapshots per field. It draws two
non-nominal members per training scenario with replacement and pairs them with time indices
five positions apart modulo eleven. Each scaled snapshot is spatially centered. The fit
removes the mean shape, runs randomized PCA with 32 extra directions and four power iterations,
then centers and orthonormalizes the functions under the grid-mean inner product. Validation
projection errors are diagnostics only. A refit can differ numerically. Check `basis_sha256`
and `released_bank` in the run protocol.

## Commands and models

```bash
python -m geouno.training.train --pack fe-pack --bank "$bank" \
  --out runs/comparison --seed 20260915 --device cuda

python -m geouno.baselines.train --model pod_deeponet --pack fe-pack --bank "$bank" \
  --out runs/comparison --seed 20260915 --device cuda

python -m geouno.baselines.train --model mionet --pack fe-pack \
  --out runs/comparison --seed 20260915 --device cuda
```

The first command is equivalent to `geouno.baselines.train --model geouno`.
The compatibility entry point `python -m geouno.common99` also runs the full 198-epoch protocol.
Use a new output directory for this version. Earlier training runs and refinement checkpoints
cannot be resumed here.

| Model argument | Architecture | Trainable parameters |
|---|---|---:|
| `geouno` or `podmix512_p1` | 32 decoder channels mixed separately for each fixed POD mode, two scalar levels | 3,468,114 |
| `deeponet_p512` or `deeponet` | 512 trunk outputs with a final GELU, two sets of branch coefficients | 1,750,530 |
| `pod_deeponet` | CNN branch with 512 fixed modes and one constant per field, coefficients divided by 513 | 141,915,522 |
| `mionet` | Separate field networks, two multiplicative branches and a 512-wide space-time trunk | 30,808,514 |
| `mionet_fnn` | MIONet with a pointwise merger with three hidden layers of width 512 | 32,385,476 |
| `fno` | Four spectral layers, two 16 by 12 frequency blocks per layer | 3,152,578 |
| `ufno` | FNO with local U-Net paths in the last two layers | 3,936,258 |
| `unet` | Four resolution levels with skip connections | 1,546,146 |

Only GeoUNO and POD-DeepONet require `--bank`. GeoUNO initializes each mode's channel weights
from the field's seeded projection head and its bias from the negative inner product of the
mean shape and the mode. Its fixed basis has no learned coordinate functions. The parent
constructor dimensions in the archived checkpoint describe initialization only.

## Epochs, validation and restart

Each epoch shuffles 6,582 training scenarios and visits all 72,939 non-nominal simulation
records. Each step uses all members at one time per scenario, with 822 batches of eight
scenarios and a final batch of six. The scenario-specific time offset advances one position
per epoch across 18 complete eleven-time cycles. CUDA training uses BF16 autocast, FP32 loss
arithmetic, AdamW with weight decay `1e-4` and gradient norm clipping at 5. The loss averages
paired RMSE terms equally over scenarios and adds 0.2 times the biased squared MMD of joint
normalized reservoir fields. [loss.py](../geouno/training/loss.py) gives the field weights,
pressure decomposition and three kernel bandwidths.

With zero-based epoch `e`, the applied rate is
`3e-4 * (0.05 + 0.95 * (1 + cos(pi * e / D)) / 2)`.
The denominator `D` is 99 for indices 0–98 and 198 for indices 99–197. At index 99 the rate
jumps to `1.575e-4`. The last applied rate is about `1.50179e-5`. The public trainer runs both
stages in one loop, carrying the last weights, AdamW moments, sampler index and best validation
candidate across the boundary.

Validation follows epoch 1 and every eleventh epoch through 198. It uses all 6,275 members
of 542 validation scenarios at time indices 4, 7 and 10. Selection minimizes the mean of four
ratios to the bundled validation reference, using temperature and pressure RMSE at index 10
and their respective averages over the three times. The reference file has SHA-256
`511262c9b30739f5c4748fc725c7c53c4715f3c593e2211a0f5fa25fb473f815`.
A custom `--reference` changes the selection protocol. Six of the 24 runs selected epoch 187.
The other 18 selected epoch 198.

Output goes to `formal/<variant>_s<seed>` under `--out`. Repeating the command resumes from
`last.pt` at the next epoch. The trainer records the learning rate in `history.json` and stores
the selected model in `best.pt`. It evaluates that model on all eleven times and writes
`best/val.json` and `best/test.json`. The test cohort contains 8,621 records in 618 scenarios.
The original jobs also evaluated intermediate 99-epoch checkpoints. These diagnostics did
not affect selection and are omitted here.

## Table metrics and limits

```bash
python -m geouno.baselines.table_metrics --pack fe-pack \
  --checkpoint runs/comparison/formal/podmix512_p1_s20260915/best.pt \
  --out runs/comparison/geouno_20260915.json --device cuda
```

Use the same evaluator for each selected checkpoint. All eight configurations use CUDA BF16
autocast in chunks of up to 16 members. Paired and ensemble-mean field RMSE use FP32
predictions and targets. To reproduce the archived relative L₂ and 6 m near-well metrics, the
evaluator rounds each prediction to FP16 in memory and compares with raw FE fields in FP64.
It pools squared errors and reference norms over time within each scenario before averaging
the relative errors across scenarios. The full prediction archive is omitted. The single
application model uses a separate FP32 inference path with TF32 disabled.

The paper runs used a single GPU per run and complete scenario batches, which can require
substantial memory, particularly for MIONet-FNN and POD-DeepONet. For interface checks,
`--smoke --device cpu` uses two short epochs, at most two scenarios and two members per split,
and endpoint-only validation and testing under `smoke/`. CPU runs use FP32. Smoke runs do
not exercise the stage boundary. Hardware, numerical libraries and nondeterministic CUDA
kernels may affect results. Repeating the recipe does not guarantee identical checkpoints.
