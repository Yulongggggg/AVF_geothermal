# Reproduce the GeoUNO results

Use Python 3.10 or newer and run the commands from the source checkout.
Install the optional inference and test packages for the complete workflow.

```bash
python -m pip install -e ".[all,dev]"
```

## Check the reported values offline

```bash
geouno paper-numbers
(cd geouno/resources/source_data && sha256sum -c SHA256SUMS)
```

The first command recalculates 674 forward quantities, 718 inference and
monitoring quantities and 52 CO₂ quantities from [stored experiment results](../geouno/resources/source_data).
It exits with a nonzero code on any mismatch at the precision used in the paper.
The second command checks the source files. Neither command trains a network.

## Run the application model

```bash
geouno download --group core
geouno verify
geouno predict --case test_01 --times 10 --threads 4 --out forecast.npz
python scripts/plot_forecast.py --case test_01 --time 10 --out forecast.png
```

The final time index is 10. The example uses the true permeability of one
test reservoir. Expect about 0.956 K and 0.698 MPa field RMSE in the reservoir
region. Table 1 instead aggregates the full scenario cohort over three seeds.
See [model identity](PROVENANCE.md) and [data formats](DATA.md).

The command-line tools use `artifacts/` in the source checkout. Set
`GEOUNO_DATA` to choose a different directory. Each download group is independent.

| Group | Approximate size | Contents |
| --- | ---: | --- |
| core | 255 MB | Checkpoint, prior factor, 24 test reservoirs and one validation pilot |
| nuts | 4.18 GB | Four chains and a forecast archive per test reservoir |
| prior | 187 MB | Input fields for refitting the prior |
| training | 168 MB | Training POD bank, first 512 modes used per field |
| fe | 134 MB | Sampling factor for the FE generator |

If direct downloads are unavailable, use Git LFS to retrieve the same
files from the pinned data commit.

```bash
git init geouno-assets
git -C geouno-assets lfs install --local
git -C geouno-assets remote add origin https://github.com/Yulongggggg/AVF_geothermal.git
git -C geouno-assets fetch --depth 1 origin e910c2cafd8c1980fdac35b8e354438410c2261b
GIT_LFS_SKIP_SMUDGE=1 git -C geouno-assets checkout --detach FETCH_HEAD
git -C geouno-assets lfs pull --include="geouno_*.pt,prior_factor_*.npy,reservoirs_*.tar"
geouno download --group core --from-dir geouno-assets
```

## Condition on well data

```bash
geouno prepare-cases --check
geouno run --config multiwell_opt17 --case test_01 --method esmda --threads 4
geouno run --config multiwell_opt17 --case test_01 --method map --threads 4
```

The 17-site example conditions on local permeability and 238 temperature and
pressure measurements. The [inverse model](INVERSE.md) specifies the error
covariance, seeds and objective. To run all registered tasks except NUTS, see
[run_all_tasks.py](../scripts/run_all_tasks.py). Each full run can take many
hours. The [stored results](../reference) are available independently.

## Inspect the NUTS chains

```bash
geouno download --group nuts
geouno verify --group core nuts
geouno nuts-verify --case test_04 --threads 4
```

Each of the 96 chains contains 1,024 retained draws. Forecasts use 64 draws
from each chain. Verification compares the recomputed scores and
[chain diagnostics](../geouno/resources/source_data/pod512/nuts/diagnostics.csv)
with the archive. The [chain protocol](../geouno/resources/source_data/pod512/nuts)
defines the convergence criteria.
Omit `--case test_04` to check all 24 reservoirs.

To sample again, run one process per chain and merge the four outputs.
The original runs used 16 CPU threads per chain.

```bash
for chain in 0 1 2 3; do
  geouno nuts-chain --case test_01 --chain "$chain" --threads 16 --out runs/nuts
done
geouno nuts-merge --case test_01 --dir runs/nuts --threads 4
```

## Training and figures

- [Geothermal training](TRAINING.md) requires the full FE corpus. The compact
  downloads include the POD bank and application cases only for those steps.
- [CO₂ benchmark](CO2.md) describes the upstream dataset, the pretrained U-FNO
  pair and training the six other configurations.
- [Figures](FIGURES.md) lists each panel and its supporting numerical examples.
  The repository displays PNG exports of the manuscript artwork.

## Tests

```bash
ruff check .
python -m pytest -q --ignore=tests/test_release.py
python -m pytest -q tests/test_release.py
```

The last command exercises downloaded artifacts. Tests for absent groups skip.
