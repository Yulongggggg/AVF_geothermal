# Model and data provenance

The application model is GeoUNO `podmix512_p1`, seed 20260915. Validation
selected epoch 198. Both outputs use 512 fixed POD modes. The released model
has 3,468,114 trainable parameters.

| Checkpoint | SHA-256 |
| --- | --- |
| Experiment archive | `8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea` |
| Downloadable model | `d99337a1ea43d8e1be50bc0e62f43557795f1c67767c291311788f5e292c127b` |

The filename includes the first eight characters of the experiment hash. The
portable file removes local path information and records the active basis
dimensions in place of inherited constructor defaults. Every saved model
tensor is identical to its counterpart in the experiment archive. The
[model loader](../geouno/model) checks the portable file against the second
digest. The [manifest](../geouno/resources/release_manifest.json) records
both digests for matching the calibration, forecasts and NUTS chains.

## Experiment records

- [Forward runs](../geouno/resources/source_data/pod512/forward) cover three
  seeds for each of eight models. Each validation score selects a checkpoint
  independently of the test results.
- [Inference runs](../geouno/resources/source_data/pod512/inverse) use the
  selected GeoUNO model. The [sampler records](../geouno/resources/source_data/pod512/nuts)
  include all four chains for every reservoir.
- [CO₂ storage](CO2.md) uses its own data, trained networks and pretrained U-FNO
  models from the original authors.

The [data snapshot](https://github.com/Yulongggggg/AVF_geothermal/tree/d3d766a2973a0064b52343a879306ec286f84c24)
is pinned by commit. The installer verifies downloaded files by SHA-256.
The [November implementation and associated records](https://github.com/Yulongggggg/AVF_geothermal/tree/49774725ec76fc1d79eeb6d0c3435ff08626f0d3)
remain available for reproducing work with the previous model.
