"""CO₂ adaptations of POD-DeepONet and MIONet on the 96 by 200 grid."""

import torch
from torch import nn

from ..baselines.models import conv_block, fnn, packed_input
from . import TIMES

H, W, CIN, NSCAL = 96, 200, 8, 6


def initialize_basis(net, path):
    """Load the leading training modes from the common CO₂ bank."""
    bank = torch.load(path, map_location="cpu", weights_only=True)
    rank = net.pod.shape[1]
    if (
        bank["split"] != "train"
        or bank["basis"][:, :rank].shape != (2, rank, H * W)
        or bank["mean"].shape != (2, H * W)
    ):
        raise ValueError("Expected a training-only POD bank on the CO2 grid")
    net.pod.copy_(bank["basis"][:, :rank].reshape_as(net.pod))
    net.mean_function.copy_(bank["mean"].reshape_as(net.mean_function))


class PODDeepONet(nn.Module):
    """Convolutional branch predicting 512 coefficients and a constant per field."""

    def __init__(self, scales, pressure_residual_scale):
        super().__init__()
        modes, hidden = 512, 1024
        self.config = dict(
            architecture="co2_stageb",
            kind="pod_deeponet512",
            scales=list(scales),
            pressure_residual_scale=float(pressure_residual_scale),
            modes=modes,
            hidden=hidden,
        )
        self.p = modes + 1
        self.branch = nn.Sequential(
            nn.Conv2d(CIN + NSCAL, 64, 5, 2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 5, 2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 21 * 47, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * self.p),
        )
        for layer in self.branch:
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.register_buffer("pod", torch.zeros(2, modes, H * W))
        self.register_buffer("mean_function", torch.zeros(2, H * W))
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("pressure_residual_scale", torch.tensor(pressure_residual_scale, dtype=torch.float32))

    def initialize_pod(self, path):
        initialize_basis(self, path)

    def forward(self, field, scalar):
        coeff = self.branch(packed_input(field, scalar)).view(-1, 2, self.p)
        with torch.autocast(field.device.type, enabled=False):
            coeff = coeff.float() / self.p
            values = torch.einsum("bcr,crn->bcn", coeff[:, :, 1:], self.pod) + self.mean_function[None]
            sg = (values[:, 0] + coeff[:, 0, :1]) * self.scales[0]
            dp = values[:, 1] * self.pressure_residual_scale + coeff[:, 1, :1] * self.scales[1]
            return torch.stack((sg, dp), 1).view(-1, 2, H, W)


class Encoder(nn.Module):
    """Spatial branch of the Jiang et al. MIONet with eight input maps."""

    def __init__(self):
        super().__init__()
        layers = [conv_block(CIN, 32, stride=(1, 2))]
        channels = 32
        for width in (64, 64, 128, 256):
            layers.extend((conv_block(channels, width, stride=(2, 2)), conv_block(width, width)))
            channels = width
        self.net = nn.Sequential(
            *layers,
            conv_block(channels, 512, kernel_size=(6, 7), padding=(0, 0)),
            nn.Flatten(),
            nn.Linear(512, 2048),
            nn.LeakyReLU(0.2),
            nn.Linear(2048, 512),
        )

    def forward(self, field):
        return self.net(field)


class MIONetField(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch1 = Encoder()
        self.branch2 = fnn([NSCAL - 1, 512, 512, 512, 512])
        self.trunk = fnn([3, 512, 512, 512, 512])
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, field, controls, points, inverse):
        branch = self.branch1(field) * self.branch2(controls)
        with torch.autocast(field.device.type, enabled=False):
            basis = self.trunk(points.float())[inverse]
        return torch.einsum("bp,bnp->bn", branch, basis) + self.b


class MIONet(nn.Module):
    """One operator per field with index-uniform time, height and radius coordinates."""

    def __init__(self, scales, pressure_residual_scale, log_times):
        super().__init__()
        self.config = dict(
            architecture="co2_stageb",
            kind="mionet",
            scales=list(scales),
            pressure_residual_scale=float(pressure_residual_scale),
            trunk_input="index_uniform_tzr_fp32",
        )
        self.fields = nn.ModuleList([MIONetField(), MIONetField()])
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("pressure_residual_scale", torch.tensor(pressure_residual_scale, dtype=torch.float32))
        z, r = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
        self.register_buffer("zr", torch.stack((z, r), -1).reshape(-1, 2))
        if log_times is None or log_times.shape != (TIMES,):
            raise ValueError("MIONet requires all 24 normalized log times")
        self.register_buffer("log_times", torch.as_tensor(log_times, dtype=torch.float32))

    def forward(self, field, scalar):
        gap = (scalar[:, -1, None].float() - self.log_times[None]).abs()
        if not (gap.amin(1) < 1e-6).all():
            raise ValueError("Time is outside the benchmark time grid")
        index, inverse = torch.unique(gap.argmin(1), return_inverse=True)
        t = index.float() / (TIMES - 1)
        points = torch.cat([t[:, None, None].expand(-1, H * W, 1), self.zr[None].expand(len(t), -1, -1)], -1)
        output = torch.stack([net(field, scalar[:, :-1], points, inverse) for net in self.fields], 1)
        return output.float().view(-1, 2, H, W) * self.scales[None, :, None, None]
