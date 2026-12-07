"""Inference-only CatGAN v4 (StyleGAN2 128x128) Generator.

Matches the frozen Epoch 250 checkpoint architecture in
saved_models/v4_stylegan2_128x128/checkpoints/generator_ema.pth.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 128
Z_DIM = 128
W_DIM = 256
CH = {4: 384, 8: 384, 16: 256, 32: 192, 64: 96, 128: 48}
SQRT2 = math.sqrt(2.0)


class PixelNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + 1e-8).to(x.dtype)


class EqualLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, lr_mul: float = 1.0, bias_init: float = 0.0, activation: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / lr_mul)
        self.bias = nn.Parameter(torch.full((out_dim,), float(bias_init)))
        self.scale = (1.0 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight.to(x.dtype) * self.scale, self.bias.to(x.dtype) * self.lr_mul)
        return F.leaky_relu(out, 0.2) * SQRT2 if self.activation else out


class MappingNetwork(nn.Module):
    def __init__(self, z_dim: int = Z_DIM, w_dim: int = W_DIM, num_layers: int = 6):
        super().__init__()
        layers = [PixelNorm(), EqualLinear(z_dim, w_dim, lr_mul=0.01)]
        layers += [EqualLinear(w_dim, w_dim, lr_mul=0.01) for _ in range(num_layers - 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ModulatedConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, upsample: bool = False, demodulate: bool = True):
        super().__init__()
        self.in_ch, self.out_ch, self.k = in_ch, out_ch, k
        self.upsample, self.demodulate = upsample, demodulate
        self.scale = 1.0 / math.sqrt(in_ch * k * k)
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, k, k))
        self.style = EqualLinear(W_DIM, in_ch, bias_init=1.0, activation=False)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        s = self.style(w)
        weight = self.weight.to(x.dtype) * self.scale
        y = F.conv2d(x * s.view(s.size(0), -1, 1, 1), weight, padding=self.k // 2)
        if self.demodulate:
            w_sq = (self.weight.float() * self.scale).square().sum(dim=(2, 3))
            d = torch.rsqrt(F.linear(s.float().square(), w_sq) + 1e-8).to(y.dtype)
            y = y * d.view(d.size(0), -1, 1, 1)
        return y


class StyledConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, upsample: bool = False):
        super().__init__()
        self.conv = ModulatedConv2d(in_ch, out_ch, 3, upsample=upsample)
        self.noise_strength = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(1, out_ch, 1, 1))

    def forward(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        noise_scale: float = 1.0,
        rng: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        out = self.conv(x, w)
        if noise_scale > 0:
            n = torch.randn(
                (out.size(0), 1, out.size(2), out.size(3)),
                generator=rng,
                device=out.device,
                dtype=out.dtype,
            )
            out = out + (self.noise_strength.to(out.dtype) * noise_scale) * n
        return F.leaky_relu(out + self.bias.to(out.dtype), 0.2) * SQRT2


class ToRGB(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.conv = ModulatedConv2d(in_ch, 3, 1, demodulate=False)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, w: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        rgb = self.conv(x, w) + self.bias.to(x.dtype)
        if skip is not None:
            rgb = rgb + F.interpolate(skip, scale_factor=2, mode="bilinear", align_corners=False)
        return rgb


class SynthesisBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv_up = StyledConv(in_ch, out_ch, upsample=True)
        self.conv = StyledConv(out_ch, out_ch)
        self.to_rgb = ToRGB(out_ch)

    def forward(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        skip: torch.Tensor,
        noise_scale: float = 1.0,
        rng: Optional[torch.Generator] = None,
    ):
        x = self.conv_up(x, w1, noise_scale, rng=rng)
        x = self.conv(x, w2, noise_scale, rng=rng)
        return x, self.to_rgb(x, w2, skip)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = MappingNetwork()
        self.register_buffer("w_avg", torch.zeros(W_DIM))
        self.const = nn.Parameter(torch.randn(1, CH[4], 4, 4))
        self.conv4 = StyledConv(CH[4], CH[4])
        self.rgb4 = ToRGB(CH[4])
        chans = [4, 8, 16, 32, 64, 128]
        self.blocks = nn.ModuleList([SynthesisBlock(CH[a], CH[b]) for a, b in zip(chans[:-1], chans[1:])])
        self.num_ws = 1 + 2 * len(self.blocks)

    def forward(
        self,
        z: torch.Tensor,
        psi: float = 0.75,
        z_color: Optional[torch.Tensor] = None,
        psi_color: float = 1.10,
        truncation_cutoff: Optional[int] = 6,
        noise_scale: float = 0.55,
        rng: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        z = z.view(z.size(0), -1)
        w = self.mapping(z)
        w_avg = self.w_avg.to(w.dtype)

        if truncation_cutoff is not None:
            cutoff = max(1, min(int(truncation_cutoff), self.num_ws - 1))
            w_pose = w_avg + psi * (w - w_avg)
            wc_raw = self.mapping(z_color.view(z_color.size(0), -1)) if z_color is not None else w
            w_col = w_avg + psi_color * (wc_raw - w_avg)
            ws = torch.cat(
                [
                    w_pose.unsqueeze(1).repeat(1, cutoff, 1),
                    w_col.unsqueeze(1).repeat(1, self.num_ws - cutoff, 1),
                ],
                dim=1,
            )
        else:
            w = w_avg + psi * (w - w_avg)
            ws = w.unsqueeze(1).repeat(1, self.num_ws, 1)

        x = self.const.to(ws.dtype).repeat(z.size(0), 1, 1, 1)
        x = self.conv4(x, ws[:, 0], noise_scale, rng=rng)
        rgb = self.rgb4(x, ws[:, 0])
        i = 1
        for blk in self.blocks:
            x, rgb = blk(x, ws[:, i], ws[:, i + 1], rgb, noise_scale, rng=rng)
            i += 2
        return rgb


def load_generator(weights_path: str, device: torch.device) -> Generator:
    model = Generator().to(device).eval()
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    return model
