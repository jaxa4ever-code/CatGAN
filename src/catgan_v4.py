"""CatGAN v4 (StyleGAN2-style, 128x128).

Mapping network (z -> w), learned 4x4 constant, weight-modulated/demodulated convs (no BatchNorm),
skip-RGB generator, equalized-LR residual discriminator (no BatchNorm, no spectral norm),
non-saturating logistic loss + lazy R1, translation/cutout-only augmentation (no color jitter),
w-space truncation, bfloat16 AMP. Saved v3 model is untouched (saved_models/v3_fastgan_128x128).
"""

import argparse
import math
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import sys
from torchvision.utils import save_image
from tqdm.auto import tqdm

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from catgan_v3 import build_dataloader  # cached 128x128 AFHQ-Cat tensors, num_workers=0

ARCH_VERSION = "catgan_v4_stylegan2_128"
SEED = 42

PROJECT_DIR = os.path.join(ROOT_DIR, "outputs", "v4_stylegan2")
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
GENERATED_DIR = os.path.join(PROJECT_DIR, "generated")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

IMAGE_SIZE = 128
BATCH_SIZE = 32
Z_DIM = 128
W_DIM = 256
CH = {4: 384, 8: 384, 16: 256, 32: 192, 64: 96, 128: 48}
SQRT2 = math.sqrt(2.0)

EPOCHS = 250
LR = 0.002
BETAS = (0.0, 0.99)
R1_GAMMA = 2.0
R1_INTERVAL = 16
STYLE_MIX_PROB = 0.5
EMA_KIMG = 10.0
SAVE_EVERY = 5

NUM_CATS = 49
GRID_COLS = 7
TRUNCATION_PSI = 0.7


# ---------------------------------------------------------------- layers
class PixelNorm(nn.Module):
    def forward(self, x):
        return x * torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + 1e-8).to(x.dtype)


class EqualLinear(nn.Module):
    def __init__(self, in_dim, out_dim, lr_mul=1.0, bias_init=0.0, activation=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / lr_mul)
        self.bias = nn.Parameter(torch.full((out_dim,), float(bias_init)))
        self.scale = (1.0 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul
        self.activation = activation

    def forward(self, x):
        out = F.linear(x, self.weight.to(x.dtype) * self.scale, self.bias.to(x.dtype) * self.lr_mul)
        return F.leaky_relu(out, 0.2) * SQRT2 if self.activation else out


class EqualConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, k, stride=1, padding=0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, k, k))
        self.scale = 1.0 / math.sqrt(in_ch * k * k)
        self.stride, self.padding = stride, padding
        self.bias = nn.Parameter(torch.zeros(out_ch)) if bias else None

    def forward(self, x):
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.conv2d(x, self.weight.to(x.dtype) * self.scale, b, stride=self.stride, padding=self.padding)


class MappingNetwork(nn.Module):
    def __init__(self, z_dim=Z_DIM, w_dim=W_DIM, num_layers=6):
        super().__init__()
        layers = [PixelNorm(), EqualLinear(z_dim, w_dim, lr_mul=0.01)]
        layers += [EqualLinear(w_dim, w_dim, lr_mul=0.01) for _ in range(num_layers - 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class ModulatedConv2d(nn.Module):
    """Exact StyleGAN2 modulation/demodulation, computed in factored form so it uses a normal
    (Tensor-Core friendly) conv instead of a slow grouped conv:
        y = demod * conv(x * style, W)   with   demod = rsqrt(style^2 @ sum_hw(W^2))
    """

    def __init__(self, in_ch, out_ch, k=3, upsample=False, demodulate=True):
        super().__init__()
        self.in_ch, self.out_ch, self.k = in_ch, out_ch, k
        self.upsample, self.demodulate = upsample, demodulate
        self.scale = 1.0 / math.sqrt(in_ch * k * k)
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, k, k))
        self.style = EqualLinear(W_DIM, in_ch, bias_init=1.0, activation=False)

    def forward(self, x, w):
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        s = self.style(w)  # [B, in_ch]
        weight = self.weight.to(x.dtype) * self.scale
        y = F.conv2d(x * s.view(s.size(0), -1, 1, 1), weight, padding=self.k // 2)
        if self.demodulate:
            w_sq = (self.weight.float() * self.scale).square().sum(dim=(2, 3))  # [out, in]
            d = torch.rsqrt(F.linear(s.float().square(), w_sq) + 1e-8).to(y.dtype)
            y = y * d.view(d.size(0), -1, 1, 1)
        return y


class StyledConv(nn.Module):
    def __init__(self, in_ch, out_ch, upsample=False):
        super().__init__()
        self.conv = ModulatedConv2d(in_ch, out_ch, 3, upsample=upsample)
        self.noise_strength = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(1, out_ch, 1, 1))

    def forward(self, x, w, noise_scale=1.0):
        out = self.conv(x, w)
        if noise_scale > 0:
            n = torch.randn(out.size(0), 1, out.size(2), out.size(3), device=out.device, dtype=out.dtype)
            out = out + (self.noise_strength.to(out.dtype) * noise_scale) * n
        return F.leaky_relu(out + self.bias.to(out.dtype), 0.2) * SQRT2


class ToRGB(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.conv = ModulatedConv2d(in_ch, 3, 1, demodulate=False)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, x, w, skip=None):
        rgb = self.conv(x, w) + self.bias.to(x.dtype)
        if skip is not None:
            rgb = rgb + F.interpolate(skip, scale_factor=2, mode="bilinear", align_corners=False)
        return rgb


class SynthesisBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv_up = StyledConv(in_ch, out_ch, upsample=True)
        self.conv = StyledConv(out_ch, out_ch)
        self.to_rgb = ToRGB(out_ch)

    def forward(self, x, w1, w2, skip, noise_scale=1.0):
        x = self.conv_up(x, w1, noise_scale)
        x = self.conv(x, w2, noise_scale)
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

    def forward(self, z, psi=1.0, style_mix_prob=0.0, update_w_avg=False, noise_scale=1.0,
                z_color=None, psi_color=1.0, truncation_cutoff=None):
        z = z.view(z.size(0), -1)
        w = self.mapping(z)
        if update_w_avg:
            with torch.no_grad():
                self.w_avg.lerp_(w.detach().float().mean(0), 0.01)

        w_avg = self.w_avg.to(w.dtype)
        if truncation_cutoff is not None:
            w_pose = w_avg + psi * (w - w_avg)
            wc_raw = self.mapping(z_color.view(z_color.size(0), -1)) if z_color is not None else w
            w_col = w_avg + psi_color * (wc_raw - w_avg)
            ws = torch.cat([
                w_pose.unsqueeze(1).repeat(1, truncation_cutoff, 1),
                w_col.unsqueeze(1).repeat(1, self.num_ws - truncation_cutoff, 1),
            ], dim=1)
        else:
            if psi < 1.0:
                w = w_avg + psi * (w - w_avg)
            ws = w.unsqueeze(1).repeat(1, self.num_ws, 1)
            if style_mix_prob > 0 and random.random() < style_mix_prob:
                w2 = self.mapping(torch.randn_like(z))
                if psi < 1.0:
                    w2 = w_avg + psi * (w2 - w_avg)
                cut = random.randint(1, self.num_ws - 1)
                ws = torch.cat([ws[:, :cut], w2.unsqueeze(1).repeat(1, self.num_ws - cut, 1)], dim=1)

        x = self.const.to(ws.dtype).repeat(z.size(0), 1, 1, 1)
        x = self.conv4(x, ws[:, 0], noise_scale)
        rgb = self.rgb4(x, ws[:, 0])
        i = 1
        for blk in self.blocks:
            x, rgb = blk(x, ws[:, i], ws[:, i + 1], rgb, noise_scale)
            i += 2
        return rgb


class DiscBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = EqualConv2d(in_ch, in_ch, 3, padding=1)
        self.conv2 = EqualConv2d(in_ch, out_ch, 3, padding=1)
        self.skip = EqualConv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        h = F.leaky_relu(self.conv1(x), 0.2) * SQRT2
        h = F.leaky_relu(self.conv2(F.avg_pool2d(h, 2)), 0.2) * SQRT2
        return (h + self.skip(F.avg_pool2d(x, 2))) / SQRT2


class MinibatchStd(nn.Module):
    def __init__(self, group=4):
        super().__init__()
        self.group = group

    def forward(self, x):
        B, C, H, W = x.shape
        G = min(self.group, B)
        if B % G:
            G = B
        y = x.float().reshape(G, -1, C, H, W)
        std = torch.sqrt(y.var(dim=0, unbiased=False) + 1e-8).mean(dim=(1, 2, 3), keepdim=True)
        return torch.cat([x, std.to(x.dtype).repeat(G, 1, H, W)], dim=1)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.from_rgb = EqualConv2d(3, CH[128], 1)
        chans = [128, 64, 32, 16, 8, 4]
        self.blocks = nn.Sequential(*[DiscBlock(CH[a], CH[b]) for a, b in zip(chans[:-1], chans[1:])])
        self.mbstd = MinibatchStd(4)
        self.conv = EqualConv2d(CH[4] + 1, CH[4], 3, padding=1)
        self.fc1 = EqualLinear(CH[4] * 16, CH[4])
        self.fc2 = EqualLinear(CH[4], 1, activation=False)

    def forward(self, x):
        h = F.leaky_relu(self.from_rgb(x), 0.2) * SQRT2
        h = self.mbstd(self.blocks(h))
        h = F.leaky_relu(self.conv(h), 0.2) * SQRT2
        return self.fc2(self.fc1(h.reshape(h.size(0), -1))).view(-1)


# ---------------------------------------------------------------- training utils
def augment(x):
    """Leak-free geometric augmentation: random horizontal flip + reflection-padded shift (no cutout blobs, no color distortion)."""
    B, C, H, W = x.shape
    flip_mask = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip_mask, x.flip(-1), x)
    sh = 8  # +/- 8 pixels (~6%) reflection shift
    tx = int(torch.randint(-sh, sh + 1, (1,)).item())
    ty = int(torch.randint(-sh, sh + 1, (1,)).item())
    if tx or ty:
        xp = F.pad(x, [sh, sh, sh, sh], mode="reflect")
        x = xp[:, :, sh + ty : sh + ty + H, sh + tx : sh + tx + W]
    return x


@torch.no_grad()
def update_ema(ema, model, step, batch):
    half_life = EMA_KIMG * 1000
    beta = 0.5 ** (batch / half_life)
    beta = min(beta, (1.0 + step) / (10.0 + step))
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - beta)
    for eb, b in zip(ema.buffers(), model.buffers()):
        eb.copy_(b)


def setup():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for d in (CHECKPOINT_DIR, GENERATED_DIR, RESULTS_DIR):
        os.makedirs(d, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("Active GPU:", torch.cuda.get_device_name(0))
    else:
        print("WARNING: CUDA not available")
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return device, amp


@torch.no_grad()
def sample_grid(
    g_ema,
    device,
    n=NUM_CATS,
    cols=GRID_COLS,
    psi=0.75,
    psi_color=1.10,
    cutoff=6,
    path=None,
    z=None,
    amp=torch.bfloat16,
    discriminator=None,
):
    """Layer-selective truncation (clean symmetrical pose on layers 0..5 + full vivid color on layers 6..10)
    with optional Discriminator + Max-Diversity Farthest-Point RGB selection so zero warm-tone collapse occurs.
    """
    g_ema.eval()
    use_amp = device.type == "cuda"

    if z is not None or discriminator is None:
        if z is None:
            z = torch.randn(n, Z_DIM, device=device)
        z_col = torch.randn_like(z)
        outs = []
        for zp, zc in zip(z.split(16), z_col.split(16)):
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp):
                c = g_ema(zp, psi=psi, z_color=zc, psi_color=psi_color, truncation_cutoff=cutoff, noise_scale=0.55)
                outs.append(c.float().clamp(-1, 1).cpu())
        imgs = torch.cat(outs)
    else:
        discriminator.eval()
        cand_n = n * 6
        z_pose = torch.randn(cand_n, Z_DIM, device=device)
        z_col = torch.randn(cand_n, Z_DIM, device=device)
        cats_list, d_list = [], []
        for zp, zc in zip(z_pose.split(32), z_col.split(32)):
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp):
                c = g_ema(zp, psi=psi, z_color=zc, psi_color=psi_color, truncation_cutoff=cutoff, noise_scale=0.55).float().clamp(-1, 1)
                s = discriminator(c).float()
            cats_list.append(c.cpu())
            d_list.append(s.cpu())
        cand_cats = torch.cat(cats_list, dim=0)
        d_scores = torch.cat(d_list, dim=0)

        keep = d_scores >= torch.quantile(d_scores, 0.45)
        pool = cand_cats[keep]
        pool_d = d_scores[keep]
        if pool.size(0) < n:
            pool, pool_d = cand_cats, d_scores

        rgb_grid = F.adaptive_avg_pool2d(pool, 4).reshape(pool.size(0), -1)
        rgb_std = pool.std(dim=(2, 3))
        desc = F.normalize(torch.cat([rgb_grid, rgb_std * 2.0], dim=1), dim=1)

        selected = [int(torch.argmax(pool_d).item())]
        min_dist = torch.cdist(desc, desc[selected[0] : selected[0] + 1]).squeeze(1)
        norm_d = (pool_d - pool_d.min()) / (pool_d.max() - pool_d.min() + 1e-8)

        for _ in range(n - 1):
            combo = min_dist + 0.25 * norm_d
            combo[selected] = -1e9
            nxt = int(torch.argmax(combo).item())
            selected.append(nxt)
            min_dist = torch.minimum(min_dist, torch.cdist(desc, desc[nxt : nxt + 1]).squeeze(1))

        imgs = pool[selected]

    if path:
        save_image(imgs, path, nrow=cols, normalize=True, value_range=(-1, 1), padding=4)
    return imgs


def train_step(real, G, D, G_ema, optG, optD, device, amp, step, force_r1=False):
    real = real.to(device, non_blocking=True)
    B = real.size(0)
    use = device.type == "cuda"

    with torch.amp.autocast("cuda", enabled=use, dtype=amp):
        z = torch.randn(B, Z_DIM, device=device)
        fake = G(z, style_mix_prob=STYLE_MIX_PROB, update_w_avg=True)
        D.zero_grad(set_to_none=True)
        both = augment(torch.cat([real, fake.detach()], 0))
        logits = D(both)
        r_log, f_log = logits[:B], logits[B:]
        d_loss = F.softplus(-r_log).mean() + F.softplus(f_log).mean()
    d_loss.backward()

    r1_val = 0.0
    if R1_GAMMA > 0 and (force_r1 or (step + 1) % R1_INTERVAL == 0):
        prev = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        try:
            r1_in = real[:16].detach().float().requires_grad_(True)
            with torch.amp.autocast("cuda", enabled=use, dtype=amp):
                out = D(augment(r1_in) if False else r1_in)
                grads = torch.autograd.grad(out.sum(), r1_in, create_graph=True)[0]
            r1 = grads.float().square().reshape(grads.size(0), -1).sum(1).mean()
        finally:
            torch.backends.cudnn.benchmark = prev
        r1_val = r1.item()
        ((0.5 * R1_GAMMA * (1 if force_r1 else R1_INTERVAL)) * r1).backward()
    optD.step()

    G.zero_grad(set_to_none=True)
    for p in D.parameters():
        p.requires_grad_(False)
    with torch.amp.autocast("cuda", enabled=use, dtype=amp):
        g_loss = F.softplus(-D(augment(fake))).mean()
    g_loss.backward()
    optG.step()
    for p in D.parameters():
        p.requires_grad_(True)

    update_ema(G_ema, G, step + 1, B)
    return d_loss.item(), g_loss.item(), r1_val


def train(epochs=EPOCHS, smoke=False, resume=True):
    device, amp = setup()
    loader = build_dataloader(BATCH_SIZE)
    G, D = Generator().to(device), Discriminator().to(device)
    import copy
    G_ema = copy.deepcopy(G).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)
    print(f"G params: {sum(p.numel() for p in G.parameters()):,} | D params: {sum(p.numel() for p in D.parameters()):,}")

    # mapping net trains at 100x lower lr via lr_mul inside EqualLinear (StyleGAN2 style)
    optG = optim.Adam(G.parameters(), lr=LR, betas=BETAS, fused=device.type == "cuda")
    optD = optim.Adam(D.parameters(), lr=LR, betas=BETAS, fused=device.type == "cuda")
    fixed_z = torch.randn(NUM_CATS, Z_DIM, device=device)

    if smoke:
        real, _ = next(iter(loader))
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        d, g, r1 = train_step(real, G, D, G_ema, optG, optD, device, amp, 0, force_r1=True)
        torch.cuda.synchronize()
        print(f"First step OK ({(time.perf_counter()-t0)*1000:.0f} ms) D={d:.3f} G={g:.3f} R1={r1:.4f}")
        t1 = time.perf_counter()
        for s in range(1, 21):
            d, g, _ = train_step(real, G, D, G_ema, optG, optD, device, amp, s)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t1) / 20 * 1000
        ep = ms * len(loader) / 1000
        print(f"Steady {ms:.1f} ms/step ({1000/ms:.1f} it/s) | ~{ep:.1f}s/epoch | {ep*epochs/60:.0f} min for {epochs} epochs | "
              f"peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
        sample_grid(G_ema, device, path=os.path.join(GENERATED_DIR, "smoke_v4.png"), z=fixed_z, amp=amp)
        print("v4 smoke test OK")
        return

    ckpt_path = os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pth")
    start, step = 0, 0
    Gl, Dl = [], []
    if resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck.get("arch_version") == ARCH_VERSION:
            G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); G_ema.load_state_dict(ck["G_ema"])
            optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
            start, step, Gl, Dl = ck["epoch"], ck["step"], ck["G_losses"], ck["D_losses"]
            fixed_z = ck["fixed_z"].to(device)
            print(f"Resumed v4 from epoch {start}/{epochs}")

    for epoch in range(start, epochs):
        # Gentle cosine LR cooldown over the final 25% of epochs to polish fine fur/whiskers
        warmup_end = int(epochs * 0.75)
        if epoch >= warmup_end:
            prog = (epoch - warmup_end) / max(1, epochs - warmup_end)
            cur_lr = LR * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        else:
            cur_lr = LR
        for pg in optG.param_groups:
            pg["lr"] = cur_lr
        for pg in optD.param_groups:
            pg["lr"] = cur_lr

        G.train(); D.train()
        sg = sd = 0.0
        last_r1 = 0.0
        bar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
        for real, _ in bar:
            d, g, r1 = train_step(real, G, D, G_ema, optG, optD, device, amp, step)
            step += 1
            last_r1 = r1 or last_r1
            sd += d; sg += g
            bar.set_postfix(D=f"{d:.3f}", G=f"{g:.3f}", R1=f"{last_r1:.3f}")
        Dl.append(sd / len(loader)); Gl.append(sg / len(loader))
        print(f"Epoch [{epoch+1}/{epochs}] D {Dl[-1]:.4f} | G {Gl[-1]:.4f} | R1 {last_r1:.4f}")

        if (epoch + 1) % SAVE_EVERY == 0 or epoch == 0 or epoch + 1 == epochs:
            sample_grid(G_ema, device, path=os.path.join(GENERATED_DIR, f"epoch_{epoch+1:03d}.png"), z=fixed_z, amp=amp)
            torch.save({"arch_version": ARCH_VERSION, "epoch": epoch + 1, "step": step,
                        "G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(),
                        "optG": optG.state_dict(), "optD": optD.state_dict(),
                        "fixed_z": fixed_z.cpu(), "G_losses": Gl, "D_losses": Dl}, ckpt_path)
            torch.save({"arch_version": ARCH_VERSION, "state_dict": G_ema.state_dict()},
                       os.path.join(CHECKPOINT_DIR, "generator_ema.pth"))
            if (epoch + 1) % 50 == 0:
                torch.save({"arch_version": ARCH_VERSION, "state_dict": G_ema.state_dict()},
                           os.path.join(CHECKPOINT_DIR, f"generator_ema_ep{epoch+1:03d}.pth"))
            plt.figure(figsize=(10, 5)); plt.plot(Gl, label="G"); plt.plot(Dl, label="D")
            plt.legend(); plt.grid(alpha=0.3); plt.title("CatGAN v4 loss")
            plt.savefig(os.path.join(RESULTS_DIR, "loss_curve.png"), dpi=120); plt.close()
            print("Checkpoint + sample grid saved")


def generate(psi, num, cols):
    device, amp = setup()
    G = Generator().to(device)
    ck = torch.load(os.path.join(CHECKPOINT_DIR, "generator_ema.pth"), map_location=device, weights_only=False)
    G.load_state_dict(ck["state_dict"])
    D = None
    full_ckpt = os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pth")
    if os.path.exists(full_ckpt):
        ck_full = torch.load(full_ckpt, map_location=device, weights_only=False)
        if "D" in ck_full:
            D = Discriminator().to(device)
            D.load_state_dict(ck_full["D"])
    path = os.path.join(GENERATED_DIR, f"generated_{num}_cats.png")
    sample_grid(G, device, n=num, cols=cols, psi=psi, path=path, amp=amp, discriminator=D)
    print("Saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--psi", type=float, default=TRUNCATION_PSI)
    ap.add_argument("--num-cats", type=int, default=NUM_CATS)
    ap.add_argument("--grid-cols", type=int, default=GRID_COLS)
    a = ap.parse_args()
    if a.generate_only:
        generate(a.psi, a.num_cats, a.grid_cols)
    else:
        train(a.epochs, smoke=a.smoke_test, resume=not a.fresh)
