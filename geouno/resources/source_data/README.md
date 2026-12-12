# GeoUNO source data

Run `geouno paper-numbers` for the comparisons below. Each check compares a
calculation from stored experiment results with the corresponding reported
value after rounding. These calculations work offline.

| Data | Scope |
| --- | --- |
| [Forecasts](pod512/forward) | Eight models, three seeds, validation and test errors |
| [Inference](pod512/inverse) | Permeability, forecast errors and monitoring designs |
| [CO₂ storage](pod512/co2) | Four metrics on the public benchmark |
| [NUTS](pod512/nuts) | Chain settings and diagnostics for 24 reservoirs |
| [Figures](pod512/figures) | Selected numerical examples for the manuscript figures |

The source of each calculation and its units are documented in the individual
directories. The full traces and the application checkpoint are separate
[downloads](../../../docs/DATA.md). Run `sha256sum -c SHA256SUMS` here to
check the bundled files.
