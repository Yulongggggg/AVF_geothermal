"""Shared initialization and field reconstruction for the fixed-POD operators.

Both models preserve the experiment's initialization order for seeded runs.
The temporary coordinate and correction networks are discarded before training.
The 512-mode geothermal readout is defined in final.py and the storage
readout in co2/models.py.
"""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .geothermal import GeothermalJointOperator

HEIGHT, WIDTH = 160, 128


def coordinates(device='cpu', height=HEIGHT, width=WIDTH):
    """Normalized (x/400, y/500) coordinates of a regular grid, row-major from y = -500 m."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=device),
                            torch.linspace(-1, 1, width, device=device), indexing='ij')
    return torch.stack((xx, yy), -1).reshape(-1, 2)


class CoordinateTrunk(nn.Module):
    """Learned spatial functions: Fourier-feature MLP for T, plain coordinate MLP for p."""

    def __init__(self, rank, width=128, octaves=6):
        super().__init__()
        self.register_buffer('frequency', math.pi * 2. ** torch.arange(octaves))

        def mlp(inputs):
            return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width),
                                 nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, rank))
        # Temperature: 1, 2, 4, 8, 16, 32 cycles over each normalized coordinate domain.
        self.temperature = mlp(2 + 4 * octaves)
        self.pressure = mlp(2)


class GeoUNOBasisHead(GeothermalJointOperator):
    """Shared base class for the geothermal and storage models.

    ``forward(field, scalar)`` maps six input channels on the 160 x 128 grid
    (``log10 k + 13.5``, reservoir mask, x/400, y/500, producer and injector distances / 400)
    and five scaled controls (rate, injection temperature, producer BHP, log time, depth)
    to physical cooling ``Delta T`` [K] and pressure change ``Delta p`` [MPa].
    """

    def __init__(self, scales, pressure_residual_scale, pod_rank=512, learned_rank=64, width=32):
        super().__init__(scales, pressure_residual_scale, width, regional=True, gates=False)
        self.config = dict(architecture='geouno_basis_head', scales=list(scales),
                           pressure_residual_scale=float(pressure_residual_scale),
                           pod_rank=pod_rank, learned_rank=learned_rank, width=width)
        self.register_buffer('sensor_coordinates', coordinates())
        self.register_buffer('pod', torch.zeros(2, pod_rank, HEIGHT, WIDTH))
        self.register_buffer('mean_function', torch.zeros(2, 1, HEIGHT, WIDTH))
        self.trunk = CoordinateTrunk(learned_rank)
        self.coefficient_delta = nn.Sequential(nn.LayerNorm(769), nn.Linear(769, 256), nn.GELU(),
                                               nn.Linear(256, 2 * (pod_rank + learned_rank)))
        nn.init.zeros_(self.coefficient_delta[-1].weight)
        nn.init.zeros_(self.coefficient_delta[-1].bias)
        self.branch_chunk = 4

    def forward(self, field, scalar, query=None, return_parts=False):
        """Predict ``[B, 2, 160, 128]`` fields, or ``[B, 2, N]`` values at ``query`` ``[N, 2]``.

        ``query`` holds normalized physical coordinates ``(x / 400, y / 500)``.
        """
        if query is not None and (query.ndim != 2 or query.shape[1] != 2):
            raise ValueError('query must be [N,2] normalized physical coordinates (x/400,y/500).')
        coefs, levels = [], []
        for j in range(0, len(field), self.branch_chunk):
            args = (field[j:j + self.branch_chunk], scalar[j:j + self.branch_chunk])
            if self.training and torch.is_grad_enabled():
                c, b = checkpoint(self.branch, *args, use_reentrant=False)
            else:
                c, b = self.branch(*args)
            coefs.append(c)
            levels.append(b)
        coeff, level = torch.cat(coefs), torch.cat(levels)
        with torch.autocast(field.device.type, enabled=False):
            basis, mean = self.basis(query)
            values = torch.einsum('bcr,crn->bcn', coeff.float(), basis) + mean[None]
            t = (values[:, 0] + level[:, 0:1]) * self.scales[0]
            p = values[:, 1] * self.pressure_residual_scale + level[:, 1:2] * self.scales[1]
            out = torch.stack((t, p), 1)
            if query is None:
                out = out.reshape(-1, 2, HEIGHT, WIDTH)
        if return_parts:
            return out, dict(coefficients=coeff, basis=basis, mean=mean, constant_coefficients=level)
        return out


def build_from_checkpoint(state):
    """Restore the geothermal model from a training or portable checkpoint."""
    from .final import FinalGeoUNO

    cfg = state["model_config"].copy()
    if cfg.pop("architecture") != "geouno_simple" or cfg.get("variant") != "podmix512_p1":
        raise ValueError("Expected a podmix512_p1 geothermal checkpoint")
    net = FinalGeoUNO(**cfg)
    net.load_state_dict(state['model'], strict=True)
    return net.eval()
