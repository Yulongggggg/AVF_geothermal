"""Joint CO₂ models trained on saturation and normalized pressure build-up."""

import torch
from torch import nn
from torch.nn import functional as F

from ..baselines.models import Block, Predictor
from ..model.blocks import CondBlock
from ..model.direct import DirectFieldOperator
from ..model.geouno import GeoUNOBasisHead, coordinates
from . import PAPER_MODELS, TRAINABLE_MODELS
from .operators import CIN, H, NSCAL, W, MIONet, PODDeepONet, initialize_basis

KINDS = TRAINABLE_MODELS
POD_RANKS = {"podmix512_p1": 512, "podmix1024_p1": 1024}
POD_MODELS = (*POD_RANKS, "pod_deeponet512")

__all__ = ["PAPER_MODELS", "KINDS", "POD_MODELS", "UFNOPodMix", "build", "count", "load"]


def widen_conv(conv, cin):
    new = nn.Conv2d(cin, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        nn.init.kaiming_uniform_(new.weight, a=5**0.5)
        new.weight[:, : conv.in_channels].copy_(conv.weight)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def widen_linear(linear, insert_at, extra):
    """Insert `extra` zero-initialised input columns at `insert_at` (behaviour unchanged for zero inputs)."""
    new = nn.Linear(linear.in_features + extra, linear.out_features, bias=linear.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :insert_at].copy_(linear.weight[:, :insert_at])
        new.weight[:, insert_at + extra :].copy_(linear.weight[:, insert_at:])
        if linear.bias is not None:
            new.bias.copy_(linear.bias)
    return new


def widen_condblock(block, cin):
    new = CondBlock(cin, block.conv1.out_channels)
    for name in ("conv2", "norm1", "norm2", "film"):
        getattr(new, name).load_state_dict(getattr(block, name).state_dict())
    new.conv1 = widen_conv(block.conv1, cin)
    if isinstance(block.skip, nn.Conv2d):
        new.skip = widen_conv(block.skip, cin)
    return new


class PhysicalBaseline(nn.Module):
    def __init__(self, kind, scales, pressure_residual_scale):
        super().__init__()
        if kind not in ("fno", "unet"):
            raise ValueError(f"Unsupported CO2 grid model {kind}")
        self.config = dict(
            architecture="ufno_physical_baseline",
            kind=kind,
            scales=list(scales),
            pressure_residual_scale=float(pressure_residual_scale),
        )
        self.predictor = Predictor(kind)
        net = self.predictor.net
        if kind == "fno":
            net.lift = widen_conv(net.lift, CIN + NSCAL)
        else:
            net.enc[0] = Block(CIN + NSCAL, net.enc[0].net[0].out_channels)
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("pressure_residual_scale", torch.tensor(float(pressure_residual_scale)))

    def forward(self, field, scalar):
        return self.predictor(field, scalar).float() * self.scales[None, :, None, None]


class UFNOPodMix(GeoUNOBasisHead):
    """GeoUNO with a separate channel weight vector for each fixed CO₂ POD mode."""

    def __init__(self, scales, pressure_residual_scale, rank=512):
        super().__init__(scales, pressure_residual_scale, pod_rank=rank, learned_rank=64, width=32)
        # Preserve the original initialization order and checkpoint metadata.
        # Only the fixed POD modes enter the expansion.
        del self.coefficient_delta, self.geology_readout, self.trunk
        self.level_head = nn.Sequential(
            nn.Linear(192 + 192 + 256 + 5 + 12, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # The run initialized and discarded two dense maps before input widening.
        for _ in range(2):
            nn.Linear(H * W, rank)
        self.grid = (H, W)
        self.sensor_coordinates = coordinates(height=H, width=W)
        self.pod = torch.zeros(2, rank, H, W)
        self.mean_function = torch.zeros(2, 1, H, W)
        self.enc[0] = widen_condblock(self.enc[0], CIN)
        self.condition[0] = widen_linear(self.condition[0], 5, NSCAL - 5)
        self.level_head[0] = widen_linear(self.level_head[0], 2 * 192 + 5, NSCAL - 5)
        heads = torch.stack([head.weight.detach().flatten() for head in (self.temperature_head, self.pressure_head)])
        del self.pressure_head
        self.mode_weight = nn.Parameter(heads[:, None, :].repeat(1, rank, 1))
        self.mode_bias = nn.Parameter(torch.zeros(2, rank))
        kind = f"podmix{rank}_p1"
        self.config.update(architecture="co2_podmix", variant=kind, kind=kind, grid=[H, W], cin=CIN, nscalar=NSCAL)

    @torch.no_grad()
    def initialize_pod(self, path):
        initialize_basis(self, path)
        basis, mean = self.basis()
        self.mode_bias.copy_(-torch.einsum("cn,crn->cr", mean, basis) / (H * W))

    def basis(self, query=None):
        if query is not None:
            raise ValueError("The CO2 model uses the fixed 96 by 200 grid")
        return self.pod.flatten(2), self.mean_function.flatten(2)[:, 0]

    def branch(self, field, scalar):
        if field.shape[1:] != (CIN, H, W) or scalar.shape != (len(field), NSCAL):
            raise ValueError("Expected eight 96 by 200 input maps and six scalars per sample")
        condition = self.condition(scalar)
        h, skips = field, []
        for i, block in enumerate(self.enc):
            h = block(F.avg_pool2d(h, 2) if i else h, condition)
            skips.append(h)
        pos = F.interpolate(field[:, 2:4], size=h.shape[-2:], mode="bilinear", align_corners=True)
        h = self.global_mix((h + self.position(pos)).flatten(2).transpose(1, 2)).transpose(1, 2).reshape(h.shape)
        features = torch.cat((h.mean((-2, -1)), h.amax((-2, -1)), scalar, self.pressure_grid(h).flatten(1)), 1)
        sg = self.decode(h, skips, condition, self.temperature_decoder)
        dp = self.decode(h, skips, condition, self.pressure_decoder)
        with torch.autocast(field.device.type, enabled=False):
            features = torch.cat((features.float(), DirectFieldOperator.well_features(field)), 1)
            coeff = []
            for i, decoder in enumerate((sg, dp)):
                maps = decoder.float().flatten(2)
                centered = maps - maps.mean(-1, keepdim=True)
                projections = torch.einsum("bkn,rn->brk", centered, self.pod[i].flatten(1)) / (H * W)
                coeff.append((projections * self.mode_weight[i]).sum(-1) + self.mode_bias[i])
            sg_level = self.temperature_head(sg.float().mean((-2, -1), keepdim=True)).flatten(1)
            return torch.stack(coeff, 1), torch.cat((sg_level, self.level_head(features)), 1)

    def forward(self, field, scalar):
        coeff, level = self.branch(field, scalar)
        with torch.autocast(field.device.type, enabled=False):
            basis, mean = self.basis()
            values = torch.einsum("bcr,crn->bcn", coeff, basis) + mean[None]
            sg = (values[:, 0] + level[:, 0:1]) * self.scales[0]
            dp = values[:, 1] * self.pressure_residual_scale + level[:, 1:2] * self.scales[1]
            return torch.stack((sg, dp), 1).reshape(-1, 2, H, W)


def build(kind, scales, residual, bank_path=None, log_times=None):
    if kind in POD_RANKS:
        net = UFNOPodMix(scales, residual, POD_RANKS[kind])
    elif kind == "pod_deeponet512":
        net = PODDeepONet(scales, residual)
    elif kind == "mionet":
        net = MIONet(scales, residual, log_times)
    elif kind in ("fno", "unet"):
        net = PhysicalBaseline(kind, scales, residual)
    else:
        raise ValueError(f"Unsupported trainable CO2 model {kind!r}. Use geouno.co2.official for U-FNO.")
    if bank_path is not None:
        if kind not in POD_MODELS:
            raise ValueError(f"{kind} does not use a POD bank")
        net.initialize_pod(bank_path)
    return net


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def load(path):
    """Restore one of the six local architectures with its complete state."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    state = checkpoint["model"]
    net = build(config["kind"], config["scales"], config["pressure_residual_scale"], log_times=state.get("log_times"))
    if config != net.config or checkpoint.get("kind", config["kind"]) != config["kind"]:
        raise ValueError("Inconsistent CO2 checkpoint configuration")
    net.load_state_dict(state, strict=True)
    return net.eval()
