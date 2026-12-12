[![GeoUNO. Six finite-element reservoir sections show temperature after ten years of injection.](docs/images/geouno.png)](docs/FIGURES.md#temperature-sections)

[![Tests](https://github.com/Yulongggggg/AVF_geothermal/actions/workflows/tests.yml/badge.svg)](https://github.com/Yulongggggg/AVF_geothermal/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-285a73.svg)](pyproject.toml)
[![Code licence](https://img.shields.io/badge/Code-MIT-007968.svg)](LICENSE)
[![Geothermal data](https://img.shields.io/badge/Geothermal%20data-CC%20BY%204.0-007968.svg)](docs/DATA.md#licence)

**GeoUNO** predicts how temperature and pressure evolve in a geothermal reservoir. A single
differentiable operator forecasts both fields across uncertain permeability realizations.
It also lets you infer permeability from well measurements and compare well locations.

[Quick start](#quick-start) · [Results](#reservoir-forecasts) · [Figure data](docs/FIGURES.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Citation](#citation-and-licences)

This page documents **v1.2.0**, released on 1 November 2026. All figures and results below
use the [data packaged with this release](geouno/resources/source_data).

## Quick start

Recompute the release tables from the saved records. This first check runs on a CPU
without downloading model weights.

```bash
git clone https://github.com/Yulongggggg/AVF_geothermal.git
cd AVF_geothermal
python -m pip install -e ".[all]"
geouno paper-numbers
```

The expected summary is `200` checks, `0` mismatches and `21` common-protocol runs.

To make a ten-year prediction, download the checkpoint, prior factor and test cases.
`geouno verify` checks the file hashes and loads the checkpoint before you run the model.

```bash
geouno download
geouno verify
geouno predict --case test_01 --times 10 --out prediction.npz
```

<details>
<summary>Use a local copy or download the assets over SSH</summary>

The [asset branch](https://github.com/Yulongggggg/AVF_geothermal/tree/artifacts-final-20261101)
uses Git LFS. The [release manifest](geouno/resources/release_manifest.json) lists the download
URLs and SHA-256 hashes. If you already have a local copy, run `geouno download --from-dir /path/to/assets`.

```bash
git clone --branch artifacts-final-20261101 --single-branch git@github.com:Yulongggggg/AVF_geothermal.git ../geouno-assets
cd ../geouno-assets
git lfs install --local
git lfs pull
cd ../AVF_geothermal
geouno download --from-dir ../geouno-assets
```

</details>

## Reservoir forecasts

How closely do the learned fields follow the finite-element (FE) simulations?
The first two columns compare ensemble means on the same color scale. The third shows
the signed difference. The last shows how much the GeoUNO predictions vary across realizations.

[![Ten-year cooling and pressure change. The maps compare the FE and GeoUNO means, signed errors and GeoUNO standard deviations.](docs/images/forecasts.png)](docs/FIGURES.md#reservoir-forecasts)

The two rows show separate test scenarios near the median ten-year field error.
The [figure guide](docs/FIGURES.md#reservoir-forecasts) gives the scenario IDs and units.

Across 618 test scenarios and 11 times, the common 99-epoch comparison gives paired
field RMSEs of **0.368 ± 0.008 K** for temperature and **0.430 ± 0.006 MPa** for pressure.
These are means and sample standard deviations over three seeds.

The [released model](docs/MODEL.md) has 3,520,755 parameters. Each field uses 1,024 fixed
proper orthogonal decomposition (POD) modes and 64 learned functions. The application examples
use the refined seed-20260915 checkpoint. Its [provenance](docs/PROVENANCE.md) and
[training schedule](docs/TRAINING.md) are documented separately.

## Well placement

For each candidate producer, the model estimates the 90th percentile of injector pressure
change across eight permeability realizations. In this 45-candidate example, GeoUNO and FE
both select the producer at **(0, 0) m**, circled in green.

[![Producer positions colored by predicted P90 injector pressure change, with a comparison against the finite-element values.](docs/images/well-design.png)](docs/FIGURES.md#well-placement)

[All six design ensembles](geouno/resources/source_data/current_figures_20261101/fig4_ranking_and_selection.csv) · [FE reference case](finite_element/README.md)

## Permeability inference

Local permeability measurements first condition the geologic prior. The ensemble smoother
with multiple data assimilation (ES-MDA) then updates the ensemble using the temperature and
pressure histories. The last map shows the permeability used to generate the observations.

[![Test reservoir 01. Log permeability before conditioning, after local measurements, after ES-MDA and in the FE input.](docs/images/permeability.png)](docs/FIGURES.md#permeability-inference)

Across 24 test reservoirs, ES-MDA reduces mean field RMSE by **48% for temperature**
and **97% for pressure** relative to the prior forecasts.

```bash
geouno run --config multiwell_opt17 --case test_01 --method esmda --threads 4
geouno run --config multiwell_opt17 --case test_01 --method map --threads 4
```

The [inverse-problem guide](docs/INVERSE.md) covers conditioning, ES-MDA, maximum a posteriori
estimation (MAP) and the No-U-Turn Sampler (NUTS).

<details>
<summary>Sampling diagnostics and saved experiments</summary>

The archive contains 1,560 task and reference scores. All 96 NUTS chains completed.
Of the 24 reservoirs, 23 passed the convergence criteria. The summaries retain `test_16`
with its diagnostic flag. Mean NUTS RMSEs are 0.645 dec for log permeability,
6.631 K for temperature and 0.474 MPa for pressure.

```bash
geouno prepare-cases --check --out runs/cases
geouno download --group nuts
```

[Diagnostic summaries](geouno/resources/source_data/final_model_20261015/nuts_summary_24.json) · [Batch experiments](docs/REPRODUCIBILITY.md)

</details>

## Monitoring design

How much does an extra monitoring location improve a forecast? Each curve averages the ratio
of forecast RMSE to prior RMSE across 24 reservoirs. Shading shows the 2.5th and 97.5th
bootstrap percentiles. Lower values indicate smaller errors.

[![Mean temperature and pressure RMSE ratios for uncertainty-guided and space-filling multiwell designs with 2 to 33 locations.](docs/images/budgets.png)](docs/FIGURES.md#monitoring-design)

For a separate near-producer metric, uncertainty-guided placement at nine locations reduces
error by **37%** relative to space-filling placement. See the
[full monitoring results](docs/images/monitoring.png) and [layout implementation](geouno/monitoring).

## CO₂ storage

The [CO₂ benchmark](docs/CO2.md) applies the two-field architecture to gas saturation and
pressure change. The example shows test case 410 at the last stored time. Pressure is in
bar here and in MPa in the geothermal examples.

[![CO₂ test case 410 at the 24th stored time. Reference fields, predictions and signed differences for saturation and pressure change.](docs/images/storage.png)](docs/FIGURES.md#co₂-storage)

[Four cases at three times](docs/images/co2.png) · [Data access and evaluation](docs/CO2.md)

## Repository guide

| Task | Start here |
| --- | --- |
| Trace a result to its arrays | [Source data](geouno/resources/source_data) and [figure guide](docs/FIGURES.md) |
| Examine the architecture | [Model](docs/MODEL.md) and [implementation](geouno/model/final.py) |
| Train GeoUNO and six deterministic baselines | [Training](docs/TRAINING.md) and [FE corpus](docs/DATA.md) |
| Run inverse and monitoring experiments | [Inference](geouno/inverse), [monitoring](geouno/monitoring) and [commands](docs/REPRODUCIBILITY.md) |
| Run a coupled FE simulation | [MOOSE reference case](finite_element/README.md) |
| Compare PCNO and conditional PNO | [Model-specific programs](comparisons/README.md) |
| Inspect the original implementations | [Source map](docs/PROVENANCE.md) and [archive](provenance) |

<details>
<summary>Development and tests</summary>

```bash
python -m pip install -e ".[all,dev]"
ruff check .
pytest -q --ignore=tests/test_release.py -m "not slow and not release and not model_execution"
python scripts/render_readme.py
```

</details>

## Citation and licences

Yulong Liu, Jonah Botvinick-Greenhouse, Yunan Yang and Chloé Arson.
*Joint operator learning for geothermal forecasting and inference under uncertainty.*
Manuscript, 2026. [Citation metadata](CITATION.cff)

The GeoUNO package uses the [MIT licence](LICENSE). The authors' geothermal weights and data
use [CC BY 4.0](docs/DATA.md#licence). The FE example retains the LGPL-2.1 licence for
`cavity`. The PCNO adaptation uses GPL-3.0-only. See [third-party terms](THIRD_PARTY.md)
for the benchmark data and other components.
