# GeoUNO

The application checkpoint `geouno_podmix512_p1_8c7913b6.pt` uses training seed
20260915 and the validation minimum at epoch 198. It contains **3,468,114 trainable
parameters**. The POD modes and mean functions are fixed buffers.

## Inputs and outputs

Six fields on the 160 × 128 grid encode `log10(k) + 13.5`, the reservoir mask, `x/400`, `y/500`,
and producer/injector distances divided by 400 m. Five scalars encode `q/3.5`, `(T_inj − 303)/10`,
`(p_prod − 20)/10`, `(log10(t) − 6)/2` and `(depth − 3.06)/0.6`, with physical units kg/s, K, MPa, s and km.
The outputs are cooling `ΔT` in K and pressure change `Δp` in MPa, on the reference grid or at query coordinates.

## Architecture

The shared encoder combines spatial inputs with the five conditioning variables.
Attention mixes the features on the coarsest grid. Two decoders use the encoder
skip connections and produce 32 feature maps per output field.

For each field, let H be the decoder maps flattened over N = 160 × 128 grid
points. Subtract each map's spatial mean. Project each centered map onto
the first 512 training-fitted POD modes for that field. Each mode has 32
trainable weights and one bias.

```text
Z[r,k] = sum_i (H[k,i] - mean_i H[k,i]) * phi[r,i] / N
a[r]   = sum_k W[r,k] * Z[r,k] + b[r]
u[i]   = mu[i] + sum_r a[r] * phi[r,i]
```

Separate scalar heads supply the spatially constant components. Cooling uses
the temperature scale for both components. Pressure change uses the residual
scale for the spatial field and the full pressure scale for its scalar level.
Queries away from the reference grid use bilinear interpolation of the POD
functions and the mean. See [the forward pass](../geouno/model/final.py).

## Load the application model

After `geouno download`, load the checkpoint in evaluation mode.

```python
from geouno import artifacts
from geouno.model import load_geouno

path = artifacts.path("model/geouno_podmix512_p1_8c7913b6.pt")
net = load_geouno(path).eval()
```

See [training](TRAINING.md) for the two stages and [provenance](PROVENANCE.md)
for the original and distributed checkpoint hashes.

## Predicting from your own permeability map

[`examples/predict_fields.py`](../examples/predict_fields.py) reads a 128 × 128 log-permeability map and
physical controls from an NPZ file. Its input keys are:

| Key | Shape | Units or meaning |
|---|---|---|
| `logk` | (128, 128) | `log10(k)` for permeability in m², over x and y in [−400, 400] m |
| `producer_xy_m` | (2,) | Producer x, y in metres; the injector is fixed at (0, −250) m |
| `q_kg_s` | scalar | Prescribed circulation rate, kg/s |
| `T_inj_K` | scalar | Injection temperature, K |
| `p_prod_MPa` | scalar | Absolute producer bottom-hole pressure, MPa |
| `depth_km` | scalar | Reservoir-center depth, km |
| `times_s` | (number of times,) | Positive forecast times, seconds |

For example, to combine a permeability map saved as `my_logk.npy` with specified operating controls:

```python
import numpy as np

np.savez("my_reservoir.npz", logk=np.load("my_logk.npy"), producer_xy_m=[0., 250.],
         q_kg_s=3.5, T_inj_K=303., p_prod_MPa=20., depth_km=3.06,
         times_s=[32183000., 126983000., 316000000.])
```

From the repository root, run:

```bash
geouno download
python examples/predict_fields.py --input my_reservoir.npz --out my_forecast.npz --threads 4
```

The output contains `cooling_K` and `pressure_change_MPa`, each with shape
`(number of times, 160, 128)`, together with times and grid coordinates. These are changes from the
initial fields, with the cooling sign convention defined above. The example uses the paper's reservoir
geometry and trained application checkpoint; [DATA.md](DATA.md) describes the grid and controls.
