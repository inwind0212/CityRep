"""Models that are functions, rebuilt from the published weights.

The location encoders are called with longitude and latitude (two float64 arrays or tensors, degrees) and return one float32
vector per position; ``Aether`` is called with AlphaEarth pixels. ``pe``, ``geoclip`` and ``satclip`` at the end open the models
of the global evaluation, whose vectors are computed when they are needed.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _double(x, device):
    return torch.as_tensor(x if torch.is_tensor(x) else np.array(x, np.float64), dtype=torch.float64, device=device)


class SinusoidalPosition:
    """Untrained reference (PE): the Sphere2Vec-sphereC position code with 64 scales between 0.001 and 360 degrees, 192 values."""

    dim = 192

    def __init__(self, device="cpu", scales=64, smallest=0.001, largest=360.0):
        self.device = device
        self.frequency = torch.as_tensor(np.pi / 180.0 / (smallest * np.exp(np.arange(scales) * np.log(largest / smallest) / (scales - 1))), device=device)

    def __call__(self, lon, lat):
        a, b = _double(lon, self.device)[:, None] * self.frequency, _double(lat, self.device)[:, None] * self.frequency
        return torch.stack([b.sin(), b.cos() * a.cos(), b.cos() * a.sin()], dim=2).flatten(1).float()


class GeoCLIP:
    """Location encoder of GeoCLIP (Vivanco Cepeda et al. 2023), 512 values. Weights: geoclip/model/weights/location_encoder_weights.pth."""

    dim = 512

    def __init__(self, weights, device="cpu"):
        self.device = device
        self.w = {k: v.to(device) for k, v in torch.load(weights, map_location="cpu", weights_only=True).items()}

    @staticmethod
    def equal_earth(lon, lat):
        a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
        lat, lon = torch.deg2rad(lat), torch.deg2rad(lon)
        root = torch.sqrt(torch.tensor(3.0))
        t = torch.asin(root / 2 * torch.sin(lat))
        x = (2 * root * lon * torch.cos(t)) / (3 * (9 * a4 * t**8 + 7 * a3 * t**6 + 3 * a2 * t**2 + a1))
        y = a4 * t**9 + a3 * t**7 + a2 * t**3 + a1 * t
        return torch.stack([x, y], dim=1) * 66.50336 / 180

    def __call__(self, lon, lat):
        # the published model works in single precision
        xy = self.equal_earth(_double(lon, self.device).float(), _double(lat, self.device).float())
        out = 0
        for i in range(3):
            w = lambda name: self.w[f"LocEnc{i}.{name}"]
            angle = 2 * np.pi * xy @ w("capsule.0.b").T
            h = torch.cat([angle.cos(), angle.sin()], dim=-1)
            for layer in (1, 3, 5):
                h = F.relu(F.linear(h, w(f"capsule.{layer}.weight"), w(f"capsule.{layer}.bias")))
            out = out + F.linear(h, w("head.0.weight"), w("head.0.bias"))
        return out


class SatCLIP:
    """Location encoder of SatCLIP ViT16-L40 (Klemmer et al. 2025), 256 values. Weights: microsoft/SatCLIP-ViT16-L40 on Hugging Face."""

    dim = 256

    def __init__(self, checkpoint, device="cpu"):
        c = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.device, self.degree = device, int(c["hyper_parameters"]["legendre_polys"])
        self.w = {k.split("location.nnet.")[1]: v.double().to(device) for k, v in c["state_dict"].items() if "location.nnet." in k}

    def harmonics(self, lon, lat):
        """Real spherical harmonics of degree 0 to 39 in the order and scaling of the authors (order 0 carries a factor pi)."""
        phi, theta = torch.deg2rad(lon + 180), torch.deg2rad(lat + 90)
        x, s, n = torch.cos(theta), torch.sin(theta), self.degree
        out = torch.empty(len(x), n * n, dtype=torch.float64, device=x.device)
        diagonal = torch.full_like(x, math.sqrt(1 / (4 * math.pi)))  # normalised P(m, m)
        for m in range(n):
            if m:
                diagonal = diagonal * s * math.sqrt((2 * m + 1) / (2 * m))
            before, now = torch.zeros_like(x), diagonal
            c, d = (torch.cos(m * phi) * math.sqrt(2), torch.sin(m * phi) * math.sqrt(2)) if m else (None, None)
            for l in range(m, n):
                if l > m:
                    a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                    b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1)) if l > m + 1 else 0.0
                    before, now = now, a * (x * now - b * before)
                if m:
                    out[:, l * l + l + m], out[:, l * l + l - m] = now * c, now * d
                else:
                    out[:, l * l + l] = now * math.pi
        return out

    def __call__(self, lon, lat):
        h = self.harmonics(_double(lon, self.device), _double(lat, self.device))
        h = torch.sin(30.0 * F.linear(h, self.w["layers.0.weight"], self.w["layers.0.bias"]))
        h = torch.sin(F.linear(h, self.w["layers.1.weight"], self.w["layers.1.bias"]))
        return F.linear(h, self.w["last_layer.weight"], self.w["last_layer.bias"]).float()


class GridNetwork:
    """Location encoder of CaLLiPer: sines and cosines at 32 scales between 100 m and 10 km of projected
    coordinates, then a residual network, 128 values. ``weights`` is a dictionary with the entries of the network;
    ``offset`` is added to the coordinates (used by the versions trained on all cities, which need one common plane)."""

    dim = 128

    def __init__(self, weights: dict, epsg: int, offset=(0.0, 0.0), device="cpu", scales=32, smallest=100.0, largest=10000.0):
        from pyproj import Transformer

        self.device, self.project, self.offset = device, Transformer.from_crs(4326, epsg, always_xy=True), offset
        self.w = {k: v.double().to(device) for k, v in weights.items()}
        self.frequency = torch.as_tensor(1.0 / (smallest * np.exp(np.arange(scales) * (math.log(largest / smallest) / (scales - 1)))), device=device)

    def __call__(self, lon, lat):
        x, y = self.project.transform(np.asarray(lon, np.float64), np.asarray(lat, np.float64))
        angle = self.angles(_double(np.stack([x + self.offset[0], y + self.offset[1]], 1), self.device))
        return self.network(torch.stack([angle.sin(), angle.cos()], dim=3).flatten(1)).float()

    def angles(self, xy):
        return xy[:, :, None] * self.frequency

    def network(self, h):
        w = self.w
        h = F.relu(F.linear(h, w["feats.0.weight"], w["feats.0.bias"]))
        for layer in (2, 3, 4, 5):
            r = F.relu(F.linear(h, w[f"feats.{layer}.w1.weight"], w[f"feats.{layer}.w1.bias"]))
            h = h + F.relu(F.linear(r, w[f"feats.{layer}.w2.weight"], w[f"feats.{layer}.w2.bias"]))
        return F.linear(h, w["class_emb.weight"])


class Space2Vec(GridNetwork):
    """Location encoder of Space2Vec: sines and cosines in three directions, 120 degrees apart, at 64 scales between 50 m and 40 km,
    then a network with one hidden layer, 64 values."""

    dim = 64

    def __init__(self, weights: dict, epsg: int, offset=(0.0, 0.0), device="cpu"):
        super().__init__(weights, epsg, offset, device, scales=64, smallest=50.0, largest=40000.0)
        self.directions = torch.tensor([[1.0, -0.5, -0.5], [0.0, math.sqrt(0.75), -math.sqrt(0.75)]], dtype=torch.float64, device=device)

    def angles(self, xy):
        return self.frequency[:, None] * (xy @ self.directions)[:, None]

    def network(self, h):
        w = self.w
        h = F.layer_norm(F.relu(F.linear(h, w["hidden.weight"], w["hidden.bias"])), w["norm.weight"].shape, w["norm.weight"], w["norm.bias"])
        return F.relu(F.linear(h, w["out.weight"], w["out.bias"]))


class Aether:
    """Image projector of AETHER: refines AlphaEarth pixels (n x 64) with a network trained on the places of a city, 128 values."""

    dim = 128

    def __init__(self, weights, device="cpu"):
        self.w = {k: v.to(device) for k, v in torch.load(weights, map_location="cpu", weights_only=True).items()}

    def __call__(self, pixels):
        w = self.w
        x = F.normalize(pixels, dim=1)
        h = F.linear(F.relu(F.linear(x, w["proj.0.weight"], w["proj.0.bias"])), w["proj.2.weight"], w["proj.2.bias"])
        h = F.normalize(h + torch.sigmoid(w["gate"]) * F.linear(x, w["shortcut.weight"], w["shortcut.bias"]), dim=1)
        h = F.gelu(F.linear(h, w["post_mlp.0.weight"], w["post_mlp.0.bias"]))
        return F.normalize(F.linear(h, w["post_mlp.3.weight"], w["post_mlp.3.bias"]), dim=1)


def pe(folder, device):
    return SinusoidalPosition(device)


def geoclip(folder, device):
    return GeoCLIP(folder / "geoclip_location_encoder.pth", device)


def satclip(folder, device):
    return SatCLIP(folder / "satclip-vit16-l40.ckpt", device)
