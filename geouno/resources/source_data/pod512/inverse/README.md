# Inference and monitoring data

The application runs used the selected podmix512_p1 checkpoint with
SHA-256 `8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea`.
The release stores the same tensors with updated metadata. The release file has
SHA-256 `d99337a1ea43d8e1be50bc0e62f43557795f1c67767c291311788f5e292c127b`.

## Forecasts

`forecasts.csv` has one row per archived task. Its keys match
`paper_task_scores.json`. The 1,464 monitoring results include 1,392 ES-MDA
forecasts with eight updates each and 72 analytic static forecasts. Each of the 24 cases
also has a prior, a static prior at 17 locations, a three-start MAP estimate
and a forecast from the final NUTS chains. The three nine-location
permeability-only configurations use the key suffix `/static`. The four
temperature-noise variants use cases 01 through 06.
These auxiliary runs are excluded from the 24-reservoir comparisons.

For each case, the stored forecast mean or MAP field was compared in float64
with the corresponding reference at time index 10. Field scores use reservoir
rows 16 through 143, inclusive. Near-well scores use cells with positive weights
in the 6 m producer block for temperature and the injector block for pressure.
RMSE and MAE use dec for log10 permeability, K for temperature and MPa for
pressure. Relative L2 divides the error norm by the reference norm within the
same support and case. Interval widths use the 95th minus the 5th percentile
of the 256 block means. MAP interval cells are empty. The original task scores
retain their native reduction precision.

## Inference costs

`inference.csv` gives seconds and evaluation counts for each 17-location case.
MAP totals cover all three starts. ES-MDA counts member responses across eight
updates. NUTS records each chain separately, including warm-up. Chain times
are summed within each reservoir. The NUTS forecast uses 64 draws per chain.
The [NUTS archive](../nuts/) contains the sampling records for all 24 reservoirs.

`forward_times.csv` pairs FE and GeoUNO forward times through 4.02 years.
Of the 108 realizations, 102 have a recorded timing for each of the 21 FE steps.
Only these 102 pairs enter the comparison. FE uses 8 MPI ranks. GeoUNO uses
8 CPU threads, preparing the input and predicting both fields at all seven
observation times in one batch. Columns `rep1` to `rep5` give times in seconds
after warm-up. Average them within each realization before comparing methods.

Multiplying each mean by 2,048 gives 110.5 h for FE and 8.6 min for GeoUNO.
The 768-fold ratio compares forward times. The separately measured 16.6 min
for ES-MDA on four CPU threads includes the ensemble updates.

## Aggregation

`geouno.paper_inverse.checks()` recomputes summary values and compares them
with the printed cells in `expected.json` and the numerical claims in the
module. Table columns follow the metric order in `_table_rows`. Means weight
each reservoir equally. Reported dispersions use sample standard deviations.
Percentage reductions use ratios of unrounded means. To reproduce normalized
monitoring curves, divide within each reservoir before taking the mean.
