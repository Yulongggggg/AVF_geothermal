"""The 512-mode GeoUNO used for both fields in the geothermal experiments.

Each decoder produces 32 feature maps. Mode-specific weights combine their
projections onto a training-fitted spatial basis. No coordinate network is
retained. Inference at arbitrary points uses bilinear interpolation.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .geouno import GeoUNOBasisHead
from .direct import DirectFieldOperator


def podmix_readout(maps, pod, weight, bias):
    """maps: B x C x N decoder feature maps of one field (fp32); pod: R x N; weight: R x C; bias: R.
    c_r = sum_k weight[r, k] <maps_k - mean(maps_k), pod_r> + bias[r], with <f, g> = N^-1 sum_i f_i g_i."""
    centred = maps - maps.mean(-1, keepdim=True)
    z = torch.einsum("bkn,rn->brk", centred, pod) / maps.shape[-1]  # B, R, C
    return (z * weight[None]).sum(-1) + bias[None]  # B, R


def podmix_bias(pod, mean_function):
    """-<mu, phi_r> per field: makes the shared-weight initialisation equal to the projection of (h - mean(h) - mu)."""
    pod, mu = pod.flatten(2), mean_function.flatten(2)[:, 0]  # 2, R, N and 2, N
    return -torch.einsum("cn,crn->cr", mu, pod) / pod.shape[-1]


class FinalGeoUNO(GeoUNOBasisHead):
    """GeoUNO with 512 fixed POD modes per field and separate scalar levels."""

    def __init__(self, scales, pressure_residual_scale, variant="podmix512_p1", pod_rank=512, learned_rank=0, width=32):
        if variant != "podmix512_p1" or (pod_rank, learned_rank) not in {(512, 0), (1024, 64)}:
            raise ValueError("Expected podmix512_p1 with 512 fixed modes per field")
        # Mirror the original experiment's constructor order to reproduce seeded
        # parameter draws. The training checkpoint recorded the parent dimensions.
        super().__init__(scales, pressure_residual_scale, pod_rank=1024, learned_rank=64, width=width)
        self.variant = variant
        self.config.update(architecture="geouno_simple", variant=variant, pod_rank=512, learned_rank=0)
        del self.coefficient_delta, self.geology_readout, self.trunk
        self.level_head = nn.Sequential(
            nn.Linear(192 + 192 + 256 + 5 + 12, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1)
        )
        self.pod = self.pod[:, :512].clone()
        heads = torch.stack(
            [self.temperature_head.weight.detach().flatten(), self.pressure_head.weight.detach().flatten()]
        )
        self.mode_weight = nn.Parameter(heads[:, None, :].repeat(1, 512, 1).clone())
        self.mode_bias = nn.Parameter(torch.zeros(2, 512))
        del self.pressure_head

    @torch.no_grad()
    def initialize_pod(self, path):
        bank = torch.load(path, map_location="cpu", weights_only=True)
        if bank.get("split") != "train" or bank["basis"].shape[1] < 512:
            raise ValueError("A training-only POD bank with at least 512 modes is required")
        self.pod.copy_(bank["basis"][:, :512].reshape_as(self.pod))
        self.mean_function.copy_(bank["mean"].reshape_as(self.mean_function))
        self.mode_bias.copy_(podmix_bias(self.pod, self.mean_function))

    def basis(self, query=None):
        if query is None:  # POD functions only
            return self.pod.flatten(2), self.mean_function.flatten(2).squeeze(1)
        grid = query.reshape(1, 1, -1, 2).expand(2, -1, -1, -1)  # same interpolation as the parent class
        pod = F.grid_sample(self.pod, grid, align_corners=True, mode="bilinear").squeeze(2)
        mean = F.grid_sample(self.mean_function, grid, align_corners=True, mode="bilinear").squeeze(2).squeeze(1)
        return pod, mean

    def forward(self, field, scalar, query=None, return_parts=False):
        self.branch_chunk = 10**9  # no gradient checkpointing
        if not self.training or query is not None or return_parts:
            return super().forward(field, scalar, query, return_parts)
        coeff, level = self.branch(field, scalar)
        with torch.autocast(field.device.type, enabled=False):
            basis, mean = self.basis(None)
            values = torch.einsum("bcr,crn->bcn", coeff.float(), basis) + mean[None]
            t = (values[:, 0] + level[:, 0:1]) * self.scales[0]
            p = values[:, 1] * self.pressure_residual_scale + level[:, 1:2] * self.scales[1]
            return torch.stack((t, p), 1).reshape(-1, 2, 160, 128)

    def branch(self, field, scalar):
        if field.shape[-2:] != (160, 128):
            raise ValueError("Sample the input function on the fixed 160 x 128 branch sensors.")
        condition = self.condition(scalar)
        h, skips = field, []
        for i, block in enumerate(self.enc):
            h = block(F.avg_pool2d(h, 2) if i else h, condition)
            skips.append(h)
        pos = F.interpolate(field[:, 2:4], size=h.shape[-2:], mode="bilinear", align_corners=True)
        shape = h.shape
        h = self.global_mix((h + self.position(pos)).flatten(2).transpose(1, 2)).transpose(1, 2).reshape(shape)
        features = torch.cat((h.mean((-2, -1)), h.amax((-2, -1)), scalar, self.pressure_grid(h).flatten(1)), 1)
        ht = self.decode(h, skips, condition, self.temperature_decoder)
        hp = self.decode(h, skips, condition, self.pressure_decoder)
        with torch.autocast(field.device.type, enabled=False):
            features = torch.cat((features.float(), DirectFieldOperator.well_features(field)), 1)
            pod = self.pod.flatten(2)
            coeff = torch.stack(
                [
                    podmix_readout(m.float().flatten(2), pod[ch], self.mode_weight[ch], self.mode_bias[ch])
                    for ch, m in enumerate((ht, hp))
                ],
                1,
            )
            level_t = self.temperature_head(ht.float().mean((-2, -1), keepdim=True)).flatten(1)
            return coeff, torch.cat((level_t, self.level_head(features.float())), 1)


def load(path):
    from .geouno import build_from_checkpoint

    return build_from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
