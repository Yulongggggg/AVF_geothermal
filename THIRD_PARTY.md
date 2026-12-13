# Third-party software

The GeoUNO Python package is MIT-licensed. It uses the following packages as installed dependencies; none of their
source code is vendored in this repository.

| Package | Used for | Licence |
|---|---|---|
| [PyTorch](https://pytorch.org) | neural operator, automatic differentiation | BSD-3-Clause |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | arrays, L-BFGS-B (MAP), special functions | BSD-3-Clause |
| [Pyro](https://pyro.ai) | NUTS kernel (`pyro.infer.NUTS`, `MCMC`) | Apache-2.0 |
| [ArviZ](https://www.arviz.org) | rank-normalized R-hat and bulk/tail ESS | Apache-2.0 |
| [iterative_ensemble_smoother](https://github.com/equinor/iterative_ensemble_smoother) (Equinor) | ES-MDA update | **GPL-3.0** (optional extra `geouno[esmda]`) |
| DFN.lab | discrete fracture networks underlying the permeability fields (upstream of this release, not distributed) | see its own terms of use |

Methods are cited in the paper: ES-MDA (Emerick and Reynolds, 2013), NUTS (Hoffman and Gelman, 2014),
rank-normalized R-hat (Vehtari et al., 2021), MMD (Gretton et al., 2012), POD-DeepONet (Lu et al., 2022),
goal-oriented A-optimal design (Attia et al., 2018), Peaceman well model (Peaceman, 1983).

## CO₂ benchmark

The CO₂ experiments use the public dataset accompanying Wen et al. (2022), obtained from the
[U-FNO repository](https://github.com/gegewen/ufno/tree/8315fd7b5bd75282b7efe42ee6b8de86543d13cc).
That repository carries a [CC BY-NC-ND 4.0 licence](https://github.com/gegewen/ufno/blob/8315fd7b5bd75282b7efe42ee6b8de86543d13cc/LICENSE);
its README supplies the original download link and does not specify a separate dataset licence.
Benchmark inputs and reference fields, including the reference fields in the gallery, are third-party
material and are excluded from GeoUNO's code and data licences. Obtain the full dataset from the provider
and follow its terms. The benchmark training implementations in `geouno/co2` are the study authors' code.
