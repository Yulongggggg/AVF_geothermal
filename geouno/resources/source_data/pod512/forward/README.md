# Geothermal forward data · December 2026

`geouno.paper_forward.checks()` reconstructs the numeric entries of Table 1 and
Tables S3, S4, S5, S6, S15 and S16 without a model download. It yields a label,
the rounded calculation and the reported value. Each mean and sample standard
deviation has its own label. The checks cover 661 table values and 13 quantities
from the evaluation protocols.

| File | Contents |
| --- | --- |
| `runs.json` | Unrounded reductions for the 24 comparison runs, validation scores, cohort counts and the two extra GeoUNO evaluations per seed |
| `application.json` | Distribution scores and paired time measurements for the fixed FP32 GeoUNO run |
| `reported.csv` | Independently transcribed table cells. The number of decimal places in each value and SD sets the rounding precision. |

## Comparison and continuation

The eight configurations are FNO, U-FNO, U-Net, DeepONet with a learned
512-dimensional trunk, POD-DeepONet, MIONet, MIONet-FNN and GeoUNO
(`podmix512_p1`). Each has seeds 20260915, 20260916 and 20260917. The parameter
counts include trainable real scalars only. The GeoUNO count is 3,468,114.

The first stage ran for 99 epochs from random initialization. Training resumed
from the end of that stage for 99 more epochs. The batch limit was eight
scenarios. Each epoch covered 6,582 training scenarios and 72,939
realization–scenario pairs. The second cosine schedule starts at 0.0001575 at
zero-based index 99. Validation used time indices 4, 7 and 10. Each
`validation_scores` entry averages four ratios to fixed validation reference
errors, one for each field at the endpoint and averaged over the three times.
Its minimum selects the checkpoint. The corresponding `validation_epochs`
are one-based. Six minima occur at epoch 187 and 18 at epoch 198.

- `test198` uses the selected checkpoint for each run. The same GeoUNO entries
  supply the last panel of S15. `test99` uses the first stage's validation
  choice. `validation198` evaluates the selected model at all 11 times on the
  542 validation scenarios containing 6,275 pairs.
- The 618 test scenarios contain 8,621 pairs at each of 11 times. Nominal runs
  are excluded. The arrays `test_members` and `tail_members` count pairs in
  matching scenario order. The other time series follow `time_seconds`, with
  the last entry representing 10 years.
- `T` is cooling in K and `P` is pressure change in MPa. Within each scenario
  and time, paired RMSE pools squared errors over members and reservoir cells.
  Mean-field RMSE first averages each ensemble at each cell. Near-well RMSE
  pools cellwise errors within 6 m of the producer for T and injector for P.
  Entries in each RMSE series are equal-scenario means. The trajectory gives
  each saved time equal weight.
- `relative_l2` holds two dimensionless values per metric, trajectory first
  and endpoint second. For each scenario the reduction divides the error norm
  by the FE norm, then averages the ratios across scenarios. For trajectories,
  both norms pool all 11 times. The mean-field variant uses the FE ensemble
  mean as its reference.
- Comparisons used BF16 autocast. Field RMSE and pressure diagnostics come
  from the original evaluation records. Near-well RMSE and relative L2 use
  separate FP64 reductions of archived FP16 predictions against FE fields.
  Each set of reductions was matched by checkpoint digest, scenario and time
  to the run records. The export checked 163,152 test scenario–time records.
- `P_tail_rmse` covers 960 pairs in 229 scenarios. The cutoff is the training
  90th percentile of each realization's maximum absolute FE injector pressure
  over time, 49.946 MPa. `inj_P90_mse` and `prod_P90_mse` use the 532 scenarios
  with at least four members. At each well, pressure is averaged over the
  6 m block before taking the ensemble P90. The series stores the mean squared
  difference between predicted and FE P90s at each time. Take square roots
  before averaging times.

## Fixed application model

S4 and S6 use seed 20260915 and the checkpoint with SHA-256
`8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea`.
The FP32 distribution evaluation covers the 532 eligible scenarios.
`field_w1` averages cellwise Wasserstein distances across the reservoir and
then across scenarios at each time. `well_w1` contains the 532 endpoint
distances between sorted block-response samples. S4 reports their median.
`well_p90_mse` uses the same order of operations as S5 for producer cooling
and injector pressure change. The resulting injector P90 RMSE is 0.830 MPa
for this run. S5 gives 0.837 MPa across the three comparison runs.

Each `wall_seconds` row contains one FE process wall time on eight MPI ranks
followed by five GPU measurements for the same prediction workload. The
108 workloads each return both fields at all 11 times. Average the five
repetitions within a workload before computing sample statistics. The speed
ratio divides the unrounded FE total by the unrounded GPU total. It applies
to the measured hardware and excludes training and checkpoint loading.

The files provide compact score reductions. They omit individual grid fields,
network weights and training logs. Across runs the sample SD uses a divisor
of two. All statistics are computed before display rounding.
