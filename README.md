# GeoUNO

**Joint neural operator for efficient geothermal forecasting and inference under uncertainty**

Yulong Liu · Jonah Botvinick-Greenhouse · Yunan Yang · Chloé Arson

[Quick start](#quick-start) · [Paper figures](docs/FIGURES.md) · [Source data](geouno/resources/source_data) · [Reproduce the results](docs/REPRODUCIBILITY.md)

GeoUNO predicts cooling and pressure change in a geothermal reservoir from a permeability
field, well locations and operating conditions. The same differentiable model supports
ten-year forecasts, well design and inference from sparse measurements.

[![Figure 1. Reservoir sections, the joint neural operator and its applications.](docs/images/fig1.png)](docs/images/fig1.png)

**Fig. 1** · A shared encoder and two decoders predict temperature and pressure. Each field
uses 512 fixed spatial modes obtained by proper orthogonal decomposition (POD).
[Model and inputs](docs/MODEL.md)

## Quick start

Python 3.10 or newer is required. The example runs on a CPU.

```bash
git clone --depth 1 https://github.com/Yulongggggg/AVF_geothermal.git
cd AVF_geothermal
python -m pip install -e .
geouno download --group core
geouno verify
geouno predict --case test_01 --times 10 --threads 4 --out forecast.npz
```

The core download is about 255 MB. It includes the selected GeoUNO checkpoint,
a permeability prior and 25 reservoir cases. The example saves the predicted
fields and their finite-element (FE) references at the last stored time.

Run `geouno paper-numbers` to check the reported values from the bundled data.
This step works offline and needs no model download.

## Reservoir forecasts

[![Figure 2. Four cooling forecasts compared with FE fields, producer temperatures and thermal power.](docs/images/fig2.png)](docs/images/fig2.png)

**Fig. 2** · The rows show cases near the 25th, 50th, 75th and 90th percentiles of
ten-year ensemble-mean cooling error. [Pressure forecasts in Fig. 3](docs/images/fig3.png)

The comparison covers 618 test scenarios. Values are mean paired field RMSE
± sample standard deviation across three training seeds.

| Evaluation | Cooling (K) | Pressure change (MPa) |
| --- | ---: | ---: |
| Trajectory, 11 times | 0.336 ± 0.004 | 0.432 ± 0.003 |
| Ten-year endpoint | 0.744 ± 0.008 | 0.601 ± 0.007 |

[Eight-model comparison](geouno/resources/source_data/pod512/forward) · [Training and validation](docs/TRAINING.md)

## Well design

[![Figure 4. Well placement, injection rate and operating choices under permeability uncertainty.](docs/images/fig4.png)](docs/images/fig4.png)

**Fig. 4** · GeoUNO and the FE simulator evaluate 164 location–rate combinations
across six ensembles and 18 operating settings across two ensembles.

## Inference and monitoring

[![Figure 5. Permeability reconstruction and ten-year forecasts for reservoir 20, with the 24-reservoir comparison.](docs/images/fig5.png)](docs/images/fig5.png)

**Fig. 5** · Measurements through year four constrain the permeability field.
Across 24 test reservoirs, ensemble smoothing with multiple data assimilation (ES-MDA)
reduces mean ten-year pressure and temperature field RMSEs by 97% and 45% relative
to prior forecasts. [Monitoring layouts and sensor budgets in Fig. 6](docs/images/fig6.png)

```bash
python -m pip install -e ".[esmda]"
geouno run --config multiwell_opt17 --case test_01 --method esmda --threads 4
```

The [inference data](geouno/resources/source_data/pod512/inverse) include all
24 reservoirs. The [NUTS diagnostics](geouno/resources/source_data/pod512/nuts)
identify one case, `test_04`, that did not meet the convergence thresholds.

## Code and data

| Task | Resources |
| --- | --- |
| Predict fields from your own inputs | [Input format](docs/MODEL.md) · [Python example](examples/predict_fields.py) |
| Check the experiments | [Reproduction guide](docs/REPRODUCIBILITY.md) · [Run records](protocols) · [Data formats](docs/DATA.md) |
| Estimate permeability | [Prior and likelihood](docs/INVERSE.md) · [Monitoring designs](geouno/monitoring) |
| Train and compare models | [Geothermal protocol](docs/TRAINING.md) · [Public CO₂ benchmark](docs/CO2.md) |
| Generate FE data | [Simulation and packing](finite_element) · [Corpus manifest](geouno/resources/training_final_20261015/corpus_manifest.json) |

The [downloads](geouno/resources/release_manifest.json) cover the application cases,
trained model and auxiliary data. Training from scratch requires the separate FE corpus.

## Citation and licence

Please cite the [manuscript and software](CITATION.cff) when using this work.
The code is available under the [MIT licence](LICENSE) and the authors’ geothermal
data and weights under [CC BY 4.0](docs/DATA.md#licence).
[Third-party terms](THIRD_PARTY.md) apply to external packages and the CO₂ benchmark.
