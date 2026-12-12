"""Geothermal comparison architectures with checkpoint-compatible parameter names.

These are the two-dimensional, two-field adaptations used in the common
198-epoch comparison. Spatial inputs have six channels and controls five.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _cbr(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1), nn.GroupNorm(8, cout), nn.GELU())


class DeepONet(nn.Module):
    def __init__(self, cin=11, p=512, tw=256, octaves=7):
        super().__init__()
        self.p = p
        self.octaves = octaves
        self.branch = nn.Sequential(
            _cbr(cin, 48),
            _cbr(48, 96),
            _cbr(96, 128),
            _cbr(128, 192),
            _cbr(192, 256),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, 2 * p),
        )
        din = 2 + 4 * octaves
        self.trunk = nn.Sequential(
            nn.Linear(din, tw), nn.GELU(), nn.Linear(tw, tw), nn.GELU(), nn.Linear(tw, tw), nn.GELU(), nn.Linear(tw, p)
        )
        self.trunk.append(nn.GELU())
        self.bias = nn.Parameter(torch.zeros(2))
        self._cc = {}

    def _coords(self, Hh, Ww, dev):
        key = (Hh, Ww, dev)
        if key not in self._cc:
            y = torch.linspace(-1, 1, Hh, device=dev)
            x = torch.linspace(-1, 1, Ww, device=dev)
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            c = torch.stack([xx, yy], -1).reshape(-1, 2)
            fs = [c]
            for k in range(self.octaves):
                w = (2.0**k) * torch.pi
                fs += [torch.sin(w * c), torch.cos(w * c)]
            self._cc[key] = torch.cat(fs, -1)
        return self._cc[key]

    def forward(self, x):
        B, _, Hh, Ww = x.shape
        coef = self.branch(x).view(B, 2, self.p)  # [B,2,p]
        basis = self.trunk(self._coords(Hh, Ww, x.device))  # [N,p]
        out = torch.einsum("bcp,np->bcn", coef, basis).view(B, 2, Hh, Ww)
        return out + self.bias.view(1, 2, 1, 1)


def packed_input(field, scalar):
    return torch.cat([field, scalar[:, :, None, None].expand(-1, -1, *field.shape[-2:])], 1)


class SpectralConv2d(nn.Module):
    """Real storage of complex weights permits multi-GPU replication."""

    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.cout = cout
        self.m1 = m1
        self.m2 = m2
        for name in ("w1", "w2"):
            self.register_parameter(
                name, nn.Parameter(torch.view_as_real(torch.rand(cin, cout, m1, m2, dtype=torch.cfloat) / (cin * cout)))
            )

    def forward(self, x):
        dt = x.dtype
        with torch.autocast(x.device.type, enabled=False):
            b, _, h, w = x.shape
            xf = torch.fft.rfft2(x.float(), norm="ortho")
            out = xf.new_zeros(b, self.cout, h, w // 2 + 1)
            m1 = min(self.m1, h // 2)
            m2 = min(self.m2, w // 2 + 1)
            for sl, weight in ((slice(0, m1), self.w1), (slice(-m1, None), self.w2)):
                out[:, :, sl, :m2] = torch.einsum(
                    "bixy,ioxy->boxy", xf[:, :, sl, :m2], torch.view_as_complex(weight.contiguous())[:, :, :m1, :m2]
                )
            return torch.fft.irfft2(out, s=(h, w), norm="ortho").to(dt)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, cin=11, cout=2, width=32):
        super().__init__()
        dims = [width, 2 * width, 4 * width, 6 * width]
        self.enc = nn.ModuleList([Block(cin, dims[0])] + [Block(a, b) for a, b in zip(dims, dims[1:])])
        self.dec = nn.ModuleList([Block(dims[i + 1] + dims[i], dims[i]) for i in (2, 1, 0)])
        self.head = nn.Conv2d(width, cout, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for block, skip in zip(self.dec, reversed(skips[:-1])):
            x = block(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True), skip], 1))
        return self.head(x)


class Fourier(nn.Module):
    def __init__(self, unet=False, width=32, modes=(16, 12), depth=4):
        super().__init__()
        self.lift = nn.Conv2d(11, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, *modes) for _ in range(depth)])
        self.skip = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(depth)])
        self.local = nn.ModuleList(
            [UNet(width, width, 16) if unet and i >= depth - 2 else nn.Identity() for i in range(depth)]
        )
        self.unet = unet
        self.head = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 2, 1))

    def forward(self, x):
        x = self.lift(x)
        for i, (spec, skip, local) in enumerate(zip(self.spec, self.skip, self.local)):
            y = spec(x) + skip(x)
            if self.unet and i >= len(self.spec) - 2:
                y = y + local(x)
            x = F.gelu(y)
        return self.head(x)


class Predictor(nn.Module):
    """Grid backbones shared with the CO2 adapters."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind in ("fno", "ufno"):
            self.net = Fourier(kind == "ufno")
        elif kind == "unet":
            self.net = UNet()
        else:
            raise ValueError(kind)

    def forward(self, field, scalar):
        return self.net(packed_input(field, scalar))


GEOUNO = "podmix512_p1"
GRID_MODELS = ("fno", "ufno", "unet")
BASELINES = ("deeponet_p512", "pod_deeponet", "mionet", "mionet_fnn", *GRID_MODELS)
ALIASES = {"geouno": GEOUNO, "deeponet": "deeponet_p512"}
COMPARISON_MODELS = (*BASELINES, GEOUNO, *ALIASES)
POD_MODELS = (GEOUNO, "pod_deeponet")
H, W = 160, 128


def canonical(kind):
    if kind not in COMPARISON_MODELS:
        raise ValueError(f"Unknown comparison model {kind!r}. Choose from {COMPARISON_MODELS}")
    return ALIASES.get(kind, kind)


class PhysicalBaseline(nn.Module):
    def __init__(self, kind, scales, pressure_residual_scale):
        super().__init__()
        self.config = dict(
            architecture="fair_physical_baseline",
            kind=kind,
            scales=list(scales),
            pressure_residual_scale=float(pressure_residual_scale),
        )
        if kind not in GRID_MODELS:
            raise ValueError(f"Unsupported geothermal grid model {kind!r}")
        self.predictor = Predictor(kind)
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("pressure_residual_scale", torch.tensor(pressure_residual_scale, dtype=torch.float32))

    def forward(self, field, scalar):
        return self.predictor(field, scalar).float() * self.scales[None, :, None, None]


class MatchedBaseline(nn.Module):
    def __init__(self, kind, scales, pressure_residual_scale):
        super().__init__()
        self.config = dict(
            architecture="matched_basis_baseline",
            kind=kind,
            scales=list(scales),
            pressure_residual_scale=float(pressure_residual_scale),
        )
        if kind == "deeponet_p512":
            self.net = DeepONet(cin=11, p=512, tw=256)
        else:
            raise ValueError(kind)
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("pressure_residual_scale", torch.tensor(pressure_residual_scale, dtype=torch.float32))

    def forward(self, field, scalar):
        return self.net(packed_input(field, scalar)).float() * self.scales[None, :, None, None]


# Geothermal adaptations of the POD-DeepONet architecture of Lu et al.
# (CMAME 393, 114778) and the two MIONet variants of Jiang et al.
# (Reliability Engineering & System Safety 251, 110392).
def fnn(sizes):
    """DeepXDE pytorch FNN: Linear layers, ReLU between them, linear output, Glorot normal weights, zero biases."""
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        linear = nn.Linear(a, b)
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def conv_block(cin, cout, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)):
    """baseline_networks.ConvBlock: Conv2d + LeakyReLU(0.2), PyTorch default initialisation."""
    return nn.Sequential(nn.Conv2d(cin, cout, kernel_size, stride, padding), nn.LeakyReLU(0.2, inplace=True))


class Encoder(nn.Module):
    """Spatial branch adapted to the 160 by 128 grid of geothermal simulations."""

    def __init__(self, cin=6, dim1=32, dim2=64, dim3=128, dim4=256, dim5=512):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(cin, dim1, stride=(1, 1)),  # source: 5 channels, stride (1, 2) for 96x200
            conv_block(dim1, dim2, stride=(2, 2)),
            conv_block(dim2, dim2),
            conv_block(dim2, dim2, stride=(2, 2)),
            conv_block(dim2, dim2),
            conv_block(dim2, dim3, stride=(2, 2)),
            conv_block(dim3, dim3),
            conv_block(dim3, dim4, stride=(2, 2)),
            conv_block(dim4, dim4),
            conv_block(dim4, dim5, kernel_size=(10, 8), padding=(0, 0)),  # source: kernel (6, 7) -> 1x1
            nn.Flatten(),
            nn.Linear(dim5, dim5 * 4),
            nn.LeakyReLU(0.2),
            nn.Linear(dim5 * 4, dim5),
        )

    def forward(self, x):
        return self.net(x)


class MIONetField(nn.Module):
    """One output field: MIONetCartesianProd(branch1=Encoder, branch2=FNN, trunk=FNN, merge 'mul',
    output_merge 'mul', output merger = None (vanilla) or FNN [512,512,512,512,1] (MIONet-FNN)), plus bias b."""

    def __init__(self, fnn_merger, p=512, n_scalars=4):
        super().__init__()
        self.branch1 = Encoder(6, dim5=p)
        self.branch2 = fnn([n_scalars, p, p, p, p])
        self.trunk = fnn([3, p, p, p, p])
        self.output_merger = fnn([p, p, p, p, 1]) if fnn_merger else None
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, maps, scalars, points, inverse):
        y_func = self.branch1(maps) * self.branch2(scalars)  # [B, p]
        y_loc = self.trunk(points)[inverse]  # [U, N, p] -> [B, N, p]
        if self.output_merger is None:
            y = torch.einsum("bp,bnp->bn", y_func, y_loc)
        else:
            y = self.output_merger(y_func[:, None, :] * y_loc).squeeze(-1)  # point-wise FNN on b ⊙ t
        return y + self.b


class MIONetBaseline(nn.Module):
    def __init__(self, kind, scales, pressure_residual_scale):
        super().__init__()
        if kind not in ("mionet", "mionet_fnn"):
            raise ValueError(kind)
        self.config = dict(
            architecture="stageb_baseline",
            kind=kind,
            scales=list(scales),
            pressure_residual_scale=float(pressure_residual_scale),
        )
        self.fields = nn.ModuleList([MIONetField(kind == "mionet_fnn") for _ in range(2)])
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("pressure_residual_scale", torch.tensor(pressure_residual_scale, dtype=torch.float32))

    def forward(self, field, scalar):
        b = field.shape[0]
        times, inverse = torch.unique(scalar[:, 3], return_inverse=True)  # trunk evaluated once per distinct time
        xy = field[0, 2:4].reshape(2, -1).T  # (x/400, y/500) on the fixed grid, [N, 2]
        if not torch.equal(field[:, 2:4], field[:1, 2:4].expand(b, -1, -1, -1)):
            raise ValueError("MIONet expects the same spatial grid for all members")
        points = torch.cat([times[:, None, None].expand(-1, xy.shape[0], 1), xy[None].expand(len(times), -1, -1)], -1)
        others = scalar[:, [0, 1, 2, 4]]
        out = torch.stack([net(field, others, points, inverse) for net in self.fields], 1)  # [B, 2, N]
        return out.float().view(b, 2, H, W) * self.scales[None, :, None, None]


class PODDeepONet(nn.Module):
    def __init__(self, scales, pressure_residual_scale, modes=512, hidden=1024):
        super().__init__()
        self.config = dict(
            architecture="stageb_baseline",
            kind="pod_deeponet",
            scales=list(scales),
            pressure_residual_scale=float(pressure_residual_scale),
            modes=modes,
            hidden=hidden,
        )
        self.modes, self.p = modes, modes + 1  # 512 POD functions + the constant
        h1, w1 = (H - 5) // 2 + 1, (W - 5) // 2 + 1  # Keras 'valid' padding, stride 2
        h2, w2 = (h1 - 5) // 2 + 1, (w1 - 5) // 2 + 1
        self.branch = nn.Sequential(
            nn.Conv2d(11, 64, 5, 2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 5, 2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * h2 * w2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * self.p),
        )
        for m in self.branch:  # Keras defaults of the source branch
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.register_buffer("pod", torch.zeros(2, modes, H * W))
        self.register_buffer("mean_function", torch.zeros(2, H * W))
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("pressure_residual_scale", torch.tensor(pressure_residual_scale, dtype=torch.float32))

    def initialize_pod(self, path):
        from ..training.pod import read_bank

        bank = read_bank(path)
        self.pod.copy_(bank["basis"][:, : self.modes])
        self.mean_function.copy_(bank["mean"])

    def forward(self, field, scalar):
        coeff = self.branch(packed_input(field, scalar)).view(-1, 2, self.p)
        with torch.autocast(field.device.type, enabled=False):
            coeff = coeff.float() / self.p  # the source's 1/p output scaling
            values = torch.einsum("bcr,crn->bcn", coeff[:, :, 1:], self.pod) + self.mean_function[None]
            level = coeff[:, :, 0:1]  # coefficient of the constant function
            t = (values[:, 0] + level[:, 0]) * self.scales[0]
            p = values[:, 1] * self.pressure_residual_scale + level[:, 1] * self.scales[1]
            return torch.stack((t, p), 1).view(-1, 2, H, W)


def _new_model(kind, scales, pressure_residual_scale):
    if kind == GEOUNO:
        from ..model import GeoUNO

        return GeoUNO(scales, pressure_residual_scale)
    if kind == "pod_deeponet":
        return PODDeepONet(scales, pressure_residual_scale)
    if kind in ("mionet", "mionet_fnn"):
        return MIONetBaseline(kind, scales, pressure_residual_scale)
    if kind == "deeponet_p512":
        return MatchedBaseline(kind, scales, pressure_residual_scale)
    return PhysicalBaseline(kind, scales, pressure_residual_scale)


def build(kind, scales, pressure_residual_scale, bank_path=None):
    """Initialize the neural parameters from scratch and attach fixed POD buffers where needed."""
    kind = canonical(kind)
    if kind in POD_MODELS and bank_path is None:
        raise ValueError(f"{kind} requires the training-only POD bank (--bank)")
    model = _new_model(kind, scales, pressure_residual_scale)
    if kind in POD_MODELS:
        if model.pod.shape[:2] != (2, 512) or model.pod.requires_grad:
            raise ValueError("Expected 512 fixed POD modes per field")
        model.initialize_pod(bank_path)
    return model


def load(path):
    """Restore a comparison checkpoint including its POD buffers, with strict key and shape checks."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    if config["architecture"] == "geouno_simple" and config.get("variant") == GEOUNO:
        from ..model import build_from_checkpoint

        return build_from_checkpoint(checkpoint).eval()
    kind = config.get("kind")
    if kind not in BASELINES:
        raise ValueError(f"Unsupported comparison checkpoint {kind!r}")
    model = _new_model(kind, config["scales"], config["pressure_residual_scale"])
    if config != model.config:
        raise ValueError("Checkpoint configuration differs from the comparison architecture")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()
