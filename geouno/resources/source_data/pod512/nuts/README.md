# NUTS results for podmix512_p1

Each of the 24 reservoirs has four independently initialized chains. Pyro 1.9.1
used 16 CPU threads per chain. The seed for chain `c` is the observation seed
plus 19000 plus `c`. Each chain has 512 warm-up steps followed by 1024 retained
draws. All 98,304 retained draws are stored. The warm-up trace records step
sizes and evaluation counts without storing latent vectors.

## Files installed by the nuts group

The four chain archives and one forecast archive for each reservoir extract
under `nuts/test_XX/`. The per-chain files are `chain_c/latent_samples.npz`
and `chain_c/diagnostics.json` for `c` in 0 through 3. The NPZ key `y` holds
the standard-normal coordinates in float64 with shape `(1, 1024, 4096)`.
The JSON identifies the case, seed, protocol, model, calibration, sample
checksum and sampler diagnostics. Each sampler ran in its own process, so
the internal Pyro label is always `chain 0`. The top-level `chain` identifies
the chain within the reservoir.

The merged files are `diagnostics.json`, `scores.json` and `forecast.npz`.
Forecasts use indices `np.linspace(0, 1023, 64, dtype=int)` in each chain,
concatenated in chain order. The 256 ten-year members include
`field_samples` of shape `(256, 2, 128, 128)` in K and MPa,
`logk_samples` of shape `(256, 128, 128)` and `qoi_samples` of shape
`(256, 2, 2)` indexed by member, channel and well. The two wells are the
producer and injector in that order. Near-well RMSE uses pointwise errors
of the ensemble mean on the positive support of the corresponding case mask.

## Verification

Install the core and nuts groups. Run `geouno verify --group nuts` to check
the installed file hashes and `geouno nuts-verify --case test_04` to reproduce
one reservoir. Omitting the case selects the entire cohort.

`diagnostics.csv` summarizes rank-normalized split R-hat, bulk and tail
effective sample sizes across 4096 coordinates and the sum of four chain
times and potential counts including warm-up. All reservoirs had zero
divergences. Only `test_04` failed the convergence thresholds of maximum
R-hat at most 1.05 and both minimum effective sample sizes at least 200.
It remains in every full-cohort calculation. A successful verification
for this case reproduces its failed convergence flag.

`protocol.json` records the original checkpoint and calibration digests.
The release removes local paths from metadata and keeps the same model
tensors. For original chains the manifest and calibration must identify
the source checkpoint. The calibration values digest covers the source
checkpoint hash and all four variance arrays, serialized as sorted compact
JSON. New chains use the released checkpoint and calibration file digests.
