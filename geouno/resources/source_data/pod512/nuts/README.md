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
The [four-chain diagnostics](https://github.com/Yulongggggg/AVF_geothermal/blob/06462479206d7d1b48f1590a6d6d15fb986d3830/geouno/resources/source_data/pod512/inverse/inference.csv) cover all 24 reservoirs in the comparison.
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

`protocol.json` records the original checkpoint and calibration digests.
The released files keep the same model tensors and variances with portable
metadata. For original chains the manifest and calibration must identify
the source checkpoint. The calibration values digest covers the source
checkpoint hash and all four variance arrays, serialized as sorted compact
JSON. New chains use the released checkpoint and calibration file digests.
