# Figure guide for GeoUNO v1.2.0

[Project home](../README.md) · [Data index](../geouno/resources/source_data) · [Plotting script](../scripts/render_readme.py)

All six homepage graphics can be rebuilt from the arrays and CSV files in this checkout.
From the repository root, run the following commands.

```bash
python -m pip install -e ".[all]"
python scripts/render_readme.py
```

The script writes six PNG files to `docs/images/`. It requires no model weights,
training data or GPU. It checks data ranges and the selected design before plotting.
The [geothermal archive](../geouno/resources/source_data/current_figures_20261101)
contains array descriptions and selection rules. Its application checkpoint has SHA-256
`f39894ff83e04f47b2a9098f0e387540e1390cf12b9d7f8726dc815dffd16dbb`.

## Temperature sections

![Six reservoir sections showing FE temperatures from blue to red.](images/geouno.png)

The six planes show the `temperature_C` arrays from
[fig1_stage_fe_fields.npz](../geouno/resources/source_data/current_figures_20261101/fig1_stage_fe_fields.npz)
at 316,000,000 seconds. The shared color scale spans 20 to 95 °C.
The first and last stored realizations of three scenarios share the same well coordinates.
Each plane represents its own 800 m × 800 m simulation. The spacing and perspective
illustrate the stack and carry no distance information.
[Selection and temperature conversion](../geouno/resources/source_data/current_figures_20261101/fig1_stage_definitions.json)

## Reservoir forecasts

![FE and predicted means, signed error and ensemble standard deviation for cooling and pressure change.](images/forecasts.png)

The cooling example is `v4s00003` with 20 realizations. The pressure example is
`v4n00283` with seven. Each was selected near the median ten-year ensemble-mean field
RMSE for its own quantity in the 532-scenario gallery cohort. The common 99-epoch
comparison uses a [separate 618-scenario cohort](../geouno/resources/source_data/common99).

The script reads `figure2_a_row1_*` and `figure3_a_row1_*` in
[fig2_3_plot_arrays.npz](../geouno/resources/source_data/current_figures_20261101/fig2_3_plot_arrays.npz).
Cooling is initial temperature minus current temperature in K. Pressure change is in MPa.
Both difference maps subtract the FE mean from the GeoUNO mean directly, retaining the
mean pressure bias. The final column gives the GeoUNO ensemble standard deviation (SD).
[Scenario selection](../geouno/resources/source_data/current_figures_20261101/fig2_3_selection.json)

## Well placement

![Positions and FE comparisons for the 45 producer candidates in ensemble E1.](images/well-design.png)

For ensemble E1, the arrays `pos`, `fe_op_p90` and `up_op_p90` in
[fig4_location_group_0.npz](../geouno/resources/source_data/current_figures_20261101/fig4_location_group_0.npz)
give 45 producer positions and the FE and GeoUNO estimates of the 90th percentile
of injector pressure change. The estimates use eight shared permeability realizations.
The dashed line indicates equality. Both methods minimize the objective at `v4s00003`.
[Other ensembles and objectives](../geouno/resources/source_data/current_figures_20261101/fig4_ranking_and_selection.csv)

## Permeability inference

![Log-permeability maps for test reservoir 01, from the prior to the reference.](images/permeability.png)

All four maps use a common decimal logarithmic scale for permeability in m².
The columns use `prior`, `static_prior`, `esmda` and `truth` with the suffix
`_log10_permeability` in
[fig5_fields_and_pressure_members.npz](../geouno/resources/source_data/current_figures_20261101/fig5_fields_and_pressure_members.npz).
The local-data column uses static observations only. ES-MDA also assimilates the dynamic
temperature and pressure measurements. The fourth column shows the FE input for `test_01`.
[Errors across all reservoirs](../geouno/resources/source_data/current_figures_20261101/fig5_reservoir_errors.csv)

## Monitoring design

![Forecast-to-prior RMSE ratios across multiwell monitoring budgets.](images/budgets.png)

The curves use the `multiwell` rows of
[fig6_budget_curves.csv](../geouno/resources/source_data/current_figures_20261101/fig6_budget_curves.csv).
The two placement rules are `opt` and `space`. At each budget, the forecast RMSE
is divided by the corresponding prior RMSE *within each reservoir*, then averaged
over 24 reservoirs. Bands use the saved percentiles of 10,000 bootstrap resamples.
[Well layouts and bootstrap settings](../geouno/resources/source_data/current_figures_20261101/fig6_monitoring_geometry.json)

## CO₂ storage

![Reference and predicted saturation and pressure fields, with signed errors.](images/storage.png)

The example uses the second case in the [gallery manifest](../geouno/resources/source_data/final_model_20261015/co2_gallery_manifest.json).
It ranks 250th out of 500 cases by the gallery's joint error criterion. The script uses
test index 409 and time index 23 in zero-based numbering. It selects active rows
from the [saved arrays](../geouno/resources/source_data/final_model_20261015/co2_visualization.npz),
masks inactive cells, and stretches the display vertically for readability.
Gas saturation is dimensionless. Pressure change is in bar. Differences use the saved
predictions minus the reference without clipping predictions to the physical range.

[Benchmark protocol](CO2.md) · [Four-case gallery](images/co2.png) · [Provider terms](../THIRD_PARTY.md#co₂-benchmark)
