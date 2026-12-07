"""CatGAN v3 (FastGAN-ResNet 128x128): Ultra-Fast High-Definition Cat Synthesis on CUDA.

Combines StyleGAN2 Multi-Scale ToRGB Skip Pyramid + Lazy R1 with FastGAN GLU High-Res Blocks,
Skip-Layer Excitation (SLE), Discriminator Self-Supervised Reconstruction, Self-Attention,
channels_last bfloat16 Tensor Cores, fused CUDA Adam, and pre-cached tensor loading (~17s/epoch).
"""

import argparse
import copy
import math
import os
import random
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from datasets import concatenate_datasets, load_dataset
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from tqdm.auto import tqdm

# ==========================================
# CONFIGURATION & DIRECTORY HIERARCHY
# ==========================================
ARCH_VERSION = "catgan_v3_fast128"
SEED = 42

PROJECT_DIR = "./CatGAN_output"
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
GENERATED_DIR = os.path.join(PROJECT_DIR, "generated_images")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

DATASET_ID = "luethan2025/AFHQ-Cat-128x128"
IMAGE_SIZE = 128
BATCH_SIZE = 64

LATENT_DIM = 128
CHANNELS = 3

# FastGAN + StyleGAN2 channel schedule for sharp, high-speed 128x128 synthesis
CH_4 = 384
CH_8 = 256
CH_16 = 192
CH_32 = 128
CH_64 = 64
CH_128 = 32

# Fast-convergence + balanced D/G hyperparameters
EPOCHS = 200
LR_G = 0.00016
LR_D = 0.00030  # Stronger TTUR for D so Hinge D_loss stays ~1.0-1.3 instead of 1.9
BETAS = (0.0, 0.99)
R1_GAMMA = 0.25  # Light R1 smoothing since spectral_norm is already active
R1_INTERVAL = 16
REC_WEIGHT = 0.5  # FastGAN self-supervised real reconstruction weight in D
EMA_MAX_DECAY = 0.9985
SAVE_EVERY = 5

# Configurable sample generation (49 images -> 7 rows x 7 columns at 128x128)
NUM_SAMPLES = 49
NUM_CATS = 49
GRID_COLS = 7
TRUNCATION = 1.6  # Variance-renormalized outlier clip (preserves std=1.0 for BatchNorm!)


def setup_environment(seed: int = SEED) -> tuple[torch.device, torch.dtype, bool]:
    """Configure RNGs, cuDNN benchmark, mixed-precision dtype, and local folders."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    for directory in (PROJECT_DIR, DATASET_DIR, CHECKPOINT_DIR, GENERATED_DIR, RESULTS_DIR):
        os.makedirs(directory, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_scaler = not use_bf16
    else:
        amp_dtype = torch.float32
        use_scaler = False

    print(f"PyTorch:         {torch.__version__}")
    print(f"Torchvision:     {torchvision.__version__}")
    print(f"CUDA build:      {torch.version.cuda}")
    print(f"Device:          {device}")
    if torch.cuda.is_available():
        print(f"Active GPU:      {torch.cuda.get_device_name(0)}")
        print(f"cuDNN benchmark: {torch.backends.cudnn.benchmark} (channels_last NHWC enabled)")
        print(f"AMP precision:   {amp_dtype} (GradScaler={use_scaler})")
    else:
        print("WARNING: CUDA GPU is not available! Running on CPU will be very slow.")
    print(f"Project Dir:     {os.path.abspath(PROJECT_DIR)}")

    return device, amp_dtype, use_scaler


# ==========================================
# ULTRA-FAST PRE-CACHED 128x128 DATASET PIPELINE
# ==========================================
class AFHQCatDataset(Dataset):
    """Pre-applies Resize(128)+CenterCrop(128) once into a uint8 RAM tensor (265 MB)
    and runs RandomHorizontalFlip + Normalize((-1, 1)) at tensor speed for zero PIL CPU lag.
    """

    def __init__(self, hf_ds, img_col: str, image_size: int = IMAGE_SIZE):
        spatial_tf = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.PILToTensor(),
        ])
        self.data = torch.stack([spatial_tf(img.convert("RGB")) for img in hf_ds[img_col]])
        self.flip = transforms.RandomHorizontalFlip(p=0.5)
        self.normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int):
        img_u8 = self.flip(self.data[idx])
        img = self.normalize(img_u8.float().div_(255.0))
        return img, 0


def build_dataloader(batch_size: int = BATCH_SIZE) -> DataLoader:
    """Load 128x128 AFHQ-Cat dataset from ./CatGAN_output/dataset with Windows-safe DataLoader."""
    print(f"Loading & pre-caching {DATASET_ID} tensors in RAM (cache_dir={DATASET_DIR})...")
    hf_ds_dict = load_dataset(DATASET_ID, cache_dir=DATASET_DIR)
    hf_dataset = concatenate_datasets([hf_ds_dict[split] for split in hf_ds_dict.keys()])

    image_col = next(col for col, val in hf_dataset[0].items() if hasattr(val, "convert"))
    cat_dataset = AFHQCatDataset(hf_dataset, image_col, image_size=IMAGE_SIZE)

    # num_workers=0 avoids Windows multiprocessing issues while pre-cached tensor slicing takes <0.5ms
    dataloader = DataLoader(
        cat_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    print("Dataset ready!")
    print(f"Resolution:               {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Total aligned cat images: {len(cat_dataset)}")
    print(f"Total batches per epoch:  {len(dataloader)} (batch_size={batch_size})")
    return dataloader


# ==========================================
# FASTGAN + STYLEGAN2 HYBRID 128x128 ARCHITECTURE
# ==========================================
class SelfAttention(nn.Module):
    """Global spatial self-attention at 16x16 so left/right eyes, ears, and whiskers align."""

    def __init__(self, in_dim: int):
        super().__init__()
        attn_dim = max(in_dim // 8, 16)
        self.query = spectral_norm(nn.Conv2d(in_dim, attn_dim, 1))
        self.key = spectral_norm(nn.Conv2d(in_dim, attn_dim, 1))
        self.value = spectral_norm(nn.Conv2d(in_dim, in_dim, 1))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.scale = attn_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.size()
        N = H * W
        q = self.query(x).reshape(B, -1, N).permute(0, 2, 1)
        k = self.key(x).reshape(B, -1, N)
        attn = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)
        v = self.value(x).reshape(B, C, N)
        out = torch.bmm(v, attn.permute(0, 2, 1)).reshape(B, C, H, W)
        return self.gamma * out + x


class SkipLayerExcitation(nn.Module):
    """FastGAN channel modulation shortcut from coarse (8x8/16x16) to fine (64x64/128x128) scales."""

    def __init__(self, low_ch: int, high_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Conv2d(low_ch, high_ch, 4, 1, 0),
            nn.SiLU(inplace=True),
            nn.Conv2d(high_ch, high_ch, 1, 1, 0),
            nn.Sigmoid(),
        )

    def forward(self, feat_high: torch.Tensor, feat_low: torch.Tensor) -> torch.Tensor:
        return feat_high * self.net(feat_low)


class NoiseInjection(nn.Module):
    """Per-pixel learnable stochastic detail injection for crisp fur and whisker micro-texture."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype)
        return x + self.weight * noise


class GenResUpBlock(nn.Module):
    """2-Conv Residual bilinear-upsampling block for rich structural synthesis at 8x8..32x32."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False)
        self.noise1 = NoiseInjection(out_ch)
        self.bn1 = nn.BatchNorm2d(out_ch)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.noise2 = NoiseInjection(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.skip = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.act(self.bn1(self.noise1(self.conv1(x_up))))
        h = self.act(self.bn2(self.noise2(self.conv2(h))))
        return (h + self.skip(x_up)) * 0.70710678


class FastUpBlock(nn.Module):
    """FastGAN gated (GLU) residual upsampling block for fast, razor-sharp 64x64 & 128x128 detail."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 2, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch * 2)
        self.noise = NoiseInjection(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        a, gate = self.bn(self.conv(x_up)).chunk(2, dim=1)
        h = self.noise(a * torch.sigmoid(gate))
        return (h + self.skip(x_up)) * 0.70710678


class ToRGB(nn.Module):
    """Multi-scale RGB projection head (StyleGAN2 skip-Generator pyramid)."""

    def __init__(self, in_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, CHANNELS, 1, 1, 0, bias=True)

    def forward(self, x: torch.Tensor, skip_rgb: torch.Tensor | None = None) -> torch.Tensor:
        rgb = self.conv(x)
        if skip_rgb is not None:
            rgb = rgb + F.interpolate(skip_rgb, scale_factor=2, mode="bilinear", align_corners=False)
        return rgb


class Generator(nn.Module):
    """128x128 FastGAN-ResNet Hybrid Skip-RGB Generator."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.stem = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, CH_4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(CH_4),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.up_8 = GenResUpBlock(CH_4, CH_8)         # 4 -> 8   (256)
        self.up_16 = GenResUpBlock(CH_8, CH_16)       # 8 -> 16  (192)
        self.attn_16 = SelfAttention(CH_16)           # 16x16 symmetry
        self.up_32 = GenResUpBlock(CH_16, CH_32)      # 16 -> 32 (128)

        self.up_64 = FastUpBlock(CH_32, CH_64)        # 32 -> 64 (64, GLU fast high-res)
        self.sle_8_64 = SkipLayerExcitation(CH_8, CH_64)

        self.up_128 = FastUpBlock(CH_64, CH_128)      # 64 -> 128 (32, GLU fast high-res)
        self.sle_16_128 = SkipLayerExcitation(CH_16, CH_128)

        self.to_rgb_32 = ToRGB(CH_32)
        self.to_rgb_64 = ToRGB(CH_64)
        self.to_rgb_128 = ToRGB(CH_128)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.unsqueeze(-1).unsqueeze(-1)
        f4 = self.stem(z)
        f8 = self.up_8(f4)
        f16 = self.attn_16(self.up_16(f8))

        f32 = self.up_32(f16)
        rgb = self.to_rgb_32(f32)

        f64 = self.sle_8_64(self.up_64(f32), f8)
        rgb = self.to_rgb_64(f64, rgb)

        f128 = self.sle_16_128(self.up_128(f64), f16)
        rgb = self.to_rgb_128(f128, rgb)
        return torch.tanh(rgb)


class DiscResDownBlock(nn.Module):
    """Spectral-Norm Residual Downsampling Block (no BatchNorm2d in Discriminator)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(in_ch, in_ch, 3, 1, 1, bias=True))
        self.conv2 = spectral_norm(nn.Conv2d(in_ch, out_ch, 3, 2, 1, bias=True))
        self.skip = spectral_norm(nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv1(x))
        h = self.act(self.conv2(h))
        s = self.skip(F.avg_pool2d(x, kernel_size=2, stride=2))
        return (h + s) * 0.70710678


class SimpleRecDecoder(nn.Module):
    """FastGAN self-supervised decoder on D's 8x8 real features -> forces rich texture learning fast."""

    def __init__(self, in_ch: int = CH_8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            spectral_norm(nn.Conv2d(in_ch, 128, 3, 1, 1)),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            spectral_norm(nn.Conv2d(128, 64, 3, 1, 1)),
            nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            spectral_norm(nn.Conv2d(64, CHANNELS, 3, 1, 1)),
            nn.Tanh(),
        )

    def forward(self, f8: torch.Tensor) -> torch.Tensor:
        return self.net(f8)


class MinibatchStdDev(nn.Module):
    """Appends across-batch feature standard deviation to prevent mode collapse."""

    def __init__(self, group_size: int = 4):
        super().__init__()
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        G = min(self.group_size, B)
        if B % G != 0:
            G = B
        y = x.float().reshape(G, -1, C, H, W)
        std = torch.sqrt(y.var(dim=0, unbiased=False) + 1e-8)
        mean_std = std.mean(dim=(1, 2, 3), keepdim=True).to(x.dtype).repeat(G, 1, H, W)
        return torch.cat([x, mean_std], dim=1)


class Discriminator(nn.Module):
    """128x128 Spectral-Norm Residual Discriminator + Self-Attention + FastGAN RecDecoder (no BatchNorm)."""

    def __init__(self):
        super().__init__()
        self.stem_64 = nn.Sequential(
            spectral_norm(nn.Conv2d(CHANNELS, CH_64, 4, 2, 1, bias=True)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down_32 = DiscResDownBlock(CH_64, CH_32)    # 64 -> 32
        self.down_16 = DiscResDownBlock(CH_32, CH_16)    # 32 -> 16
        self.attn_16 = SelfAttention(CH_16)              # 16x16 symmetry
        self.down_8 = DiscResDownBlock(CH_16, CH_8)      # 16 -> 8
        self.down_4 = DiscResDownBlock(CH_8, CH_4)       # 8 -> 4

        self.rec_dec = SimpleRecDecoder(CH_8)
        self.mbstd = MinibatchStdDev(group_size=4)
        self.final = nn.Sequential(
            spectral_norm(nn.Conv2d(CH_4 + 1, CH_4, 3, 1, 1, bias=True)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(CH_4, 1, 4, 1, 0, bias=True)),
        )

    def forward(self, x: torch.Tensor, return_rec_for_first_n: int = 0, split_real_fake: bool = False):
        h = self.stem_64(x)
        h = self.down_32(h)
        h = self.attn_16(self.down_16(h))
        f8 = self.down_8(h)
        d4 = self.down_4(f8)
        if split_real_fake:
            # Compute MinibatchStdDev separately on real half and fake half so stats never mix!
            d4_r, d4_f = d4.chunk(2, dim=0)
            h4 = torch.cat([self.mbstd(d4_r), self.mbstd(d4_f)], dim=0)
        else:
            h4 = self.mbstd(d4)
        logits = self.final(h4).view(-1)
        if return_rec_for_first_n > 0:
            rec = self.rec_dec(f8[:return_rec_for_first_n])
            return logits, rec
        return logits


# ==========================================
# FAST TRAINING & CHECKPOINT UTILITIES
# ==========================================
def sample_truncated_noise(
    num_samples: int,
    latent_dim: int = LATENT_DIM,
    threshold: float = TRUNCATION,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Clips extreme >threshold outliers AND restores unit variance (std=1.0)
    so Generator BatchNorm2d layers never wash out faces into blurry silhouettes!
    """
    z = torch.randn(num_samples, latent_dim, 1, 1, device=device)
    if threshold > 0:
        clip = max(threshold, 1.2)
        while True:
            mask = z.abs() > clip
            if not mask.any():
                break
            z = torch.where(mask, torch.randn_like(z), z)
        z = z / (z.std(dim=1, keepdim=True) + 1e-8)
    return z


def _ortho_init(tensor: torch.Tensor, gain: float) -> None:
    tmp = torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    nn.init.orthogonal_(tmp, gain=gain)
    tensor.copy_(tmp)


def weights_init(module: nn.Module) -> None:
    gain = math.sqrt(2.0 / (1.0 + 0.2 ** 2))
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        if hasattr(module, "parametrizations") and hasattr(module.parametrizations, "weight"):
            _ortho_init(module.parametrizations.weight.original.data, gain=gain)
        elif hasattr(module, "weight") and module.weight is not None:
            _ortho_init(module.weight.data, gain=gain)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, step: int, max_decay: float = EMA_MAX_DECAY) -> None:
    decay = min(max_decay, (1.0 + step) / (10.0 + step))
    ema_params = list(ema_model.parameters())
    src_params = list(model.parameters())
    torch._foreach_lerp_(ema_params, src_params, 1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.copy_(b)


def diff_augment(x: torch.Tensor) -> torch.Tensor:
    """Zero-interpolation-overhead GPU color + reflection-crop DiffAugment."""
    B, C, H, W = x.size()
    x = x + (torch.rand(B, 1, 1, 1, device=x.device, dtype=x.dtype) - 0.5) * 0.12
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (torch.rand(B, 1, 1, 1, device=x.device, dtype=x.dtype) * 0.2 + 0.9) + mean
    gray = x.mean(dim=1, keepdim=True)
    x = (x - gray) * (torch.rand(B, 1, 1, 1, device=x.device, dtype=x.dtype) * 0.3 + 0.85) + gray

    shift = 4
    tx = int(torch.randint(-shift, shift + 1, (1,), device=x.device).item())
    ty = int(torch.randint(-shift, shift + 1, (1,), device=x.device).item())
    if tx != 0 or ty != 0:
        x_pad = F.pad(x, [shift, shift, shift, shift], mode="reflect")
        x = x_pad[:, :, shift + ty : shift + ty + H, shift + tx : shift + tx + W]
    return x


def compute_r1_penalty(
    discriminator: nn.Module,
    real_images: torch.Tensor,
    use_cuda_amp: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    r1_slice = real_images[: min(16, real_images.size(0))].detach().requires_grad_(True)
    r1_amp = use_cuda_amp and (amp_dtype == torch.bfloat16)
    prev_bm = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        with torch.amp.autocast("cuda", enabled=r1_amp, dtype=amp_dtype):
            real_logits = discriminator(r1_slice)
            grads = torch.autograd.grad(
                outputs=real_logits.sum(),
                inputs=r1_slice,
                create_graph=True,
                only_inputs=True,
            )[0]
    finally:
        torch.backends.cudnn.benchmark = prev_bm
    return grads.float().square().reshape(grads.size(0), -1).sum(dim=1).mean()


def is_state_dict_compatible(model: nn.Module, state_dict: dict) -> bool:
    model_sd = model.state_dict()
    return (
        set(model_sd.keys()) == set(state_dict.keys())
        and all(v.shape == state_dict[k].shape for k, v in model_sd.items())
    )


def safe_load_generator_weights(generator: nn.Module, path: str, device: torch.device) -> bool:
    if not os.path.exists(path):
        print(f"Checkpoint not found at: {path}")
        return False
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "ema_generator" in payload:
        sd, arch = payload["ema_generator"], payload.get("arch_version", "legacy")
    elif isinstance(payload, dict) and "state_dict" in payload:
        sd, arch = payload["state_dict"], payload.get("arch_version", "legacy")
    else:
        sd, arch = payload, "raw_state_dict"

    if not is_state_dict_compatible(generator, sd):
        print(
            f"WARNING: Checkpoint at '{path}' (arch={arch}) has an older architecture "
            f"and does not match {ARCH_VERSION} ({IMAGE_SIZE}x{IMAGE_SIZE})."
        )
        return False
    generator.load_state_dict(sd)
    return True


def archive_incompatible_checkpoint(ckpt_path: str, generator: nn.Module, discriminator: nn.Module) -> None:
    if not os.path.exists(ckpt_path):
        return
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if (
            isinstance(ckpt, dict)
            and ckpt.get("arch_version") == ARCH_VERSION
            and is_state_dict_compatible(generator, ckpt.get("generator", {}))
            and is_state_dict_compatible(discriminator, ckpt.get("discriminator", {}))
        ):
            return
    except Exception:
        pass

    archive_dir = os.path.join(CHECKPOINT_DIR, "archive_legacy")
    os.makedirs(archive_dir, exist_ok=True)
    dst = os.path.join(archive_dir, f"legacy_{int(time.time())}_{os.path.basename(ckpt_path)}")
    shutil.move(ckpt_path, dst)
    print(f"Archived older checkpoint -> {dst}")


# ==========================================
# FUSED SINGLE-G-PASS TRAINING STEP & LOOP
# ==========================================
def train_step(
    real_images: torch.Tensor,
    generator: nn.Module,
    ema_generator: nn.Module,
    discriminator: nn.Module,
    optimizer_G: optim.Optimizer,
    optimizer_D: optim.Optimizer,
    scaler_G: torch.amp.GradScaler,
    scaler_D: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    global_step: int,
    force_r1: bool = False,
) -> tuple[float, float, float, int]:
    """Single-G-pass, fused-D-pass mixed-precision Hinge + FastGAN Rec + Lazy R1 step."""
    use_cuda_amp = device.type == "cuda"
    if use_cuda_amp:
        real_images = real_images.to(device, non_blocking=True, memory_format=torch.channels_last)
    else:
        real_images = real_images.to(device)
    batch_size = real_images.size(0)
    rec_n = min(16, batch_size)

    # Generate fake batch ONCE and reuse for both D (detached) and G!
    noise = torch.randn(batch_size, LATENT_DIM, 1, 1, device=device)
    with torch.amp.autocast("cuda", enabled=use_cuda_amp, dtype=amp_dtype):
        fake_images = generator(noise)

        # 1. FUSED DISCRIMINATOR PASS ([real, fake.detach()]) + FastGAN Reconstruction
        discriminator.zero_grad(set_to_none=True)
        both_aug = diff_augment(torch.cat([real_images, fake_images.detach()], dim=0))
        both_logits, rec_out = discriminator(
            both_aug, return_rec_for_first_n=rec_n, split_real_fake=True
        )
        real_logits, fake_logits = both_logits.chunk(2, dim=0)

        rec_target = F.adaptive_avg_pool2d(both_aug[:rec_n], 64)
        rec_loss = F.l1_loss(rec_out, rec_target)
        d_loss = (
            F.relu(1.0 - real_logits).mean()
            + F.relu(1.0 + fake_logits).mean()
            + REC_WEIGHT * rec_loss
        )

    scaler_D.scale(d_loss).backward()

    r1_val = 0.0
    if R1_GAMMA > 0 and (force_r1 or (global_step + 1) % R1_INTERVAL == 0):
        r1_penalty = compute_r1_penalty(discriminator, real_images, use_cuda_amp, amp_dtype)
        r1_val = r1_penalty.item()
        lazy_scale = 1.0 if force_r1 else float(R1_INTERVAL)
        scaler_D.scale((0.5 * R1_GAMMA * lazy_scale) * r1_penalty).backward()

    scaler_D.step(optimizer_D)
    scaler_D.update()

    # 2. GENERATOR STEP (reusing fake_images graph — zero second G forward pass!)
    generator.zero_grad(set_to_none=True)
    for p in discriminator.parameters():
        p.requires_grad_(False)

    with torch.amp.autocast("cuda", enabled=use_cuda_amp, dtype=amp_dtype):
        g_loss = -discriminator(diff_augment(fake_images)).mean()

    scaler_G.scale(g_loss).backward()
    scaler_G.step(optimizer_G)
    scaler_G.update()

    for p in discriminator.parameters():
        p.requires_grad_(True)

    # 3. VECTORIZED EMA UPDATE
    global_step += 1
    update_ema(ema_generator, generator, global_step)

    return d_loss.item(), g_loss.item(), r1_val, global_step


def save_loss_curve(G_losses: list[float], D_losses: list[float], out_path: str) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(G_losses, label="Generator Loss")
    plt.plot(D_losses, label="Discriminator Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CatGAN v3 (FastGAN-ResNet 128x128) Training Progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def generate_cats(
    ema_generator: nn.Module,
    device: torch.device,
    num_cats: int = NUM_CATS,
    grid_cols: int = GRID_COLS,
    truncation: float = TRUNCATION,
    out_path: str | None = None,
    show: bool = False,
    discriminator: nn.Module | None = None,
) -> torch.Tensor:
    """Generate crisp 128x128 cats with unit-variance spherical truncation + optional D realism ranking."""
    ema_generator.eval()
    with torch.no_grad():
        if discriminator is not None:
            discriminator.eval()
            cand_n = num_cats * 6
            z = sample_truncated_noise(cand_n, LATENT_DIM, threshold=truncation, device=device)
            saved_nw = []
            for m in ema_generator.modules():
                if isinstance(m, NoiseInjection):
                    saved_nw.append((m, m.weight.data.clone()))
                    m.weight.data.mul_(0.55)
            mem = torch.channels_last if device.type == "cuda" else torch.contiguous_format
            cats_chunks, d_chunks = [], []
            try:
                for z_chunk in z.split(32, dim=0):
                    c_chunk = ema_generator(z_chunk).float()
                    s_chunk = discriminator(c_chunk.to(memory_format=mem)).float()
                    cats_chunks.append(c_chunk.cpu())
                    d_chunks.append(s_chunk.cpu())
            finally:
                for m, w in saved_nw:
                    m.weight.data.copy_(w)

            cand_cats = torch.cat(cats_chunks, dim=0)
            d_scores = torch.cat(d_chunks, dim=0)

            # One-sided neon-blue glitch check (zero penalty on warm orange, ginger, calico, or green!)
            r, gr, b = cand_cats[:, 0], cand_cats[:, 1], cand_cats[:, 2]
            neon_blue = F.relu(b - torch.maximum(r, gr) - 0.18).mean(dim=(1, 2))
            mean_lum = cand_cats.mean(dim=(1, 2, 3))

            d_thresh = torch.quantile(d_scores, 0.55)
            clean_mask = (d_scores >= d_thresh) & (neon_blue < 0.035) & (mean_lum > -0.45) & (mean_lum < 0.55)
            clean_idx = torch.nonzero(clean_mask, as_tuple=False).squeeze(1)
            if clean_idx.numel() < num_cats:
                clean_idx = torch.topk(d_scores - 10.0 * neon_blue, k=min(cand_n, num_cats * 2)).indices

            pool_cats = cand_cats[clean_idx]
            pool_d = d_scores[clean_idx]

            # Max-Diversity Farthest-Point Selection across 4x4 RGB profiles so all 49 cats look distinct!
            desc = F.adaptive_avg_pool2d(pool_cats, 4).reshape(pool_cats.size(0), -1)
            desc = F.normalize(desc, dim=1)

            selected = [int(torch.argmax(pool_d).item())]
            min_dist = torch.cdist(desc, desc[selected[0] : selected[0] + 1]).squeeze(1)
            norm_d = (pool_d - pool_d.min()) / (pool_d.max() - pool_d.min() + 1e-8)

            for _ in range(num_cats - 1):
                combo = min_dist + 0.30 * norm_d
                combo[selected] = -1e9
                nxt = int(torch.argmax(combo).item())
                selected.append(nxt)
                new_dist = torch.cdist(desc, desc[nxt : nxt + 1]).squeeze(1)
                min_dist = torch.minimum(min_dist, new_dist)

            fake_cats = pool_cats[selected].cpu()
        else:
            z = sample_truncated_noise(num_cats, LATENT_DIM, threshold=truncation, device=device)
            fake_cats = ema_generator(z).float().cpu()

    if out_path is not None:
        save_image(
            fake_cats,
            out_path,
            normalize=True,
            value_range=(-1, 1),
            nrow=grid_cols,
            padding=4,
        )
        print(f"Saved {num_cats}-cat {IMAGE_SIZE}x{IMAGE_SIZE} grid ({grid_cols} cols) -> {out_path}")

    if show:
        grid = make_grid(fake_cats, nrow=grid_cols, normalize=True, value_range=(-1, 1), padding=4)
        plt.figure(figsize=(12, 12))
        plt.axis("off")
        plt.title(f"CatGAN 128x128 - {num_cats} Generated Cats ({grid_cols}x{num_cats // grid_cols})")
        plt.imshow(grid.permute(1, 2, 0))
        plt.show()

    return fake_cats


def train_gan(
    epochs: int = EPOCHS,
    num_samples: int = NUM_SAMPLES,
    grid_cols: int = GRID_COLS,
    smoke_test: bool = False,
    resume: bool = True,
) -> None:
    device, amp_dtype, use_scaler = setup_environment()
    dataloader = build_dataloader()

    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    generator = Generator().to(device, memory_format=mem_fmt)
    discriminator = Discriminator().to(device, memory_format=mem_fmt)
    generator.apply(weights_init)
    discriminator.apply(weights_init)

    print(f"Generator parameters:     {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")

    ema_generator = copy.deepcopy(generator).to(device, memory_format=mem_fmt).eval()
    for p in ema_generator.parameters():
        p.requires_grad_(False)

    use_fused = device.type == "cuda"
    optimizer_G = optim.Adam(generator.parameters(), lr=LR_G, betas=BETAS, fused=use_fused)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR_D, betas=BETAS, fused=use_fused)

    scaler_G = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_D = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def lr_lambda(ep: int) -> float:
        warmup_end = int(epochs * 0.70)
        if ep < warmup_end:
            return 1.0
        progress = (ep - warmup_end) / max(1, epochs - warmup_end)
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler_G = optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=lr_lambda)
    scheduler_D = optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda=lr_lambda)

    fixed_noise = sample_truncated_noise(num_samples, LATENT_DIM, threshold=TRUNCATION, device=device)

    if smoke_test:
        print("\nRunning 128x128 FastGAN-ResNet GPU + AMP + R1 smoke test...")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()

        generator.train()
        discriminator.train()
        real_images, _ = next(iter(dataloader))

        t0 = time.perf_counter()
        d_loss, g_loss, r1_val, _ = train_step(
            real_images, generator, ema_generator, discriminator,
            optimizer_G, optimizer_D, scaler_G, scaler_D,
            device, amp_dtype, global_step=0, force_r1=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_first = time.perf_counter() - t0

        t1 = time.perf_counter()
        for s in range(10):
            d_loss2, g_loss2, _, _ = train_step(
                real_images, generator, ema_generator, discriminator,
                optimizer_G, optimizer_D, scaler_G, scaler_D,
                device, amp_dtype, global_step=1 + s, force_r1=False,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_steady = (time.perf_counter() - t1) / 10.0

        peak_vram_gb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        )
        est_epoch_sec = t_steady * len(dataloader) * 1.04

        print(
            f"Smoke test OK | D_loss: {d_loss2:.4f} | G_loss: {g_loss2:.4f} | "
            f"R1_penalty: {r1_val:.3e}"
        )
        print(
            f"First step (w/ R1): {t_first * 1000:.0f} ms | "
            f"Steady step: {t_steady * 1000:.1f} ms ({1.0 / t_steady:.1f} it/s) | "
            f"Peak VRAM: {peak_vram_gb:.2f} GB"
        )
        print(
            f"Estimated epoch time ({len(dataloader)} batches): ~{est_epoch_sec:.1f}s "
            f"(~{est_epoch_sec * epochs / 60:.1f} min total for {epochs} epochs!)"
        )

        smoke_grid_path = os.path.join(GENERATED_DIR, "smoke_test_128_grid.png")
        generate_cats(
            ema_generator,
            device=device,
            num_cats=num_samples,
            grid_cols=grid_cols,
            truncation=TRUNCATION,
            out_path=smoke_grid_path,
            show=False,
        )
        print("Fast 128x128 smoke test completed with zero errors!")
        return

    latest_ckpt_path = os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pth")
    archive_incompatible_checkpoint(latest_ckpt_path, generator, discriminator)

    start_epoch = 0
    global_step = 0
    G_losses: list[float] = []
    D_losses: list[float] = []

    if resume and os.path.exists(latest_ckpt_path):
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        generator.load_state_dict(ckpt["generator"])
        ema_generator.load_state_dict(ckpt["ema_generator"])
        discriminator.load_state_dict(ckpt["discriminator"])
        optimizer_G.load_state_dict(ckpt["optimizer_G"])
        optimizer_D.load_state_dict(ckpt["optimizer_D"])
        # Refresh base LRs so updated TTUR settings take effect cleanly when resuming!
        for pg in optimizer_G.param_groups:
            pg["lr"] = LR_G
            pg["initial_lr"] = LR_G
        for pg in optimizer_D.param_groups:
            pg["lr"] = LR_D
            pg["initial_lr"] = LR_D
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", start_epoch * len(dataloader))
        G_losses = ckpt.get("G_losses", [])
        D_losses = ckpt.get("D_losses", [])
        if "fixed_noise" in ckpt and ckpt["fixed_noise"].shape == fixed_noise.shape:
            fixed_noise = ckpt["fixed_noise"].to(device)
        scheduler_G = optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=lr_lambda, last_epoch=start_epoch - 1)
        scheduler_D = optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda=lr_lambda, last_epoch=start_epoch - 1)
        print(
            f"Resumed {ARCH_VERSION} cleanly from epoch {start_epoch}/{epochs} "
            f"(active LR_G={optimizer_G.param_groups[0]['lr']:.6f}, LR_D={optimizer_D.param_groups[0]['lr']:.6f})!"
        )

    print(
        f"\nStarting CatGAN v3 (FastGAN-ResNet 128x128) | Epochs: {start_epoch + 1}..{epochs} | "
        f"LR_G: {LR_G} | LR_D: {LR_D} | R1: {R1_GAMMA} | Rec: {REC_WEIGHT}"
    )

    for epoch in range(start_epoch, epochs):
        generator.train()
        discriminator.train()

        epoch_G_loss = 0.0
        epoch_D_loss = 0.0
        last_r1 = 0.0

        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
        for real_images, _ in progress:
            d_loss, g_loss, r1_val, global_step = train_step(
                real_images, generator, ema_generator, discriminator,
                optimizer_G, optimizer_D, scaler_G, scaler_D,
                device, amp_dtype, global_step,
            )
            if r1_val > 0:
                last_r1 = r1_val
            epoch_D_loss += d_loss
            epoch_G_loss += g_loss
            progress.set_postfix({
                "D": f"{d_loss:.3f}",
                "G": f"{g_loss:.3f}",
                "R1": f"{last_r1:.3f}",
            })

        scheduler_G.step()
        scheduler_D.step()

        avg_G_loss = epoch_G_loss / len(dataloader)
        avg_D_loss = epoch_D_loss / len(dataloader)
        G_losses.append(avg_G_loss)
        D_losses.append(avg_D_loss)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"D Loss: {avg_D_loss:.4f} | G Loss: {avg_G_loss:.4f} | R1: {last_r1:.4f}"
        )

        if (epoch + 1) % SAVE_EVERY == 0 or epoch == 0 or (epoch + 1) == epochs:
            ema_generator.eval()
            with torch.no_grad():
                samples = ema_generator(fixed_noise).float().cpu()

            save_image(
                samples,
                os.path.join(GENERATED_DIR, f"epoch_{epoch + 1:03d}.png"),
                normalize=True,
                value_range=(-1, 1),
                nrow=grid_cols,
                padding=4,
            )

            ckpt_payload = {
                "arch_version": ARCH_VERSION,
                "image_size": IMAGE_SIZE,
                "latent_dim": LATENT_DIM,
                "epoch": epoch + 1,
                "global_step": global_step,
                "generator": generator.state_dict(),
                "ema_generator": ema_generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "optimizer_G": optimizer_G.state_dict(),
                "optimizer_D": optimizer_D.state_dict(),
                "fixed_noise": fixed_noise.cpu(),
                "G_losses": G_losses,
                "D_losses": D_losses,
            }
            torch.save(ckpt_payload, latest_ckpt_path)
            torch.save(
                {"arch_version": ARCH_VERSION, "state_dict": ema_generator.state_dict()},
                os.path.join(CHECKPOINT_DIR, "generator_ema.pth"),
            )
            save_loss_curve(G_losses, D_losses, os.path.join(RESULTS_DIR, "loss_curve.png"))
            print(f"Checkpoint and {num_samples} sharp 128x128 EMA samples saved!")

    print("\nCatGAN v3 (128x128) training completed!")
    torch.save(
        {"arch_version": ARCH_VERSION, "state_dict": ema_generator.state_dict()},
        os.path.join(CHECKPOINT_DIR, "generator_ema.pth"),
    )
    torch.save(
        {"arch_version": ARCH_VERSION, "state_dict": generator.state_dict()},
        os.path.join(CHECKPOINT_DIR, "generator.pth"),
    )
    torch.save(
        {"arch_version": ARCH_VERSION, "state_dict": discriminator.state_dict()},
        os.path.join(CHECKPOINT_DIR, "discriminator.pth"),
    )
    generate_cats(
        ema_generator,
        device=device,
        num_cats=num_samples,
        grid_cols=grid_cols,
        truncation=TRUNCATION,
        out_path=os.path.join(GENERATED_DIR, f"generated_{num_samples}_cats.png"),
        show=False,
    )
    print(f"Final 128x128 models and sample grid saved to {PROJECT_DIR}!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or sample from CatGAN v3 (128x128) on CUDA GPU.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 128x128 benchmark + save 16-cat grid.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"Training epochs (default: {EPOCHS}).")
    parser.add_argument("--num-cats", type=int, default=NUM_CATS, help=f"Number of cats per grid (default: {NUM_CATS}).")
    parser.add_argument("--grid-cols", type=int, default=GRID_COLS, help=f"Columns per grid (default: {GRID_COLS}).")
    parser.add_argument("--truncation", type=float, default=TRUNCATION, help=f"Truncation threshold (default: {TRUNCATION}).")
    parser.add_argument("--fresh", action="store_true", help="Start fresh even if a checkpoint exists.")
    parser.add_argument("--generate-only", action="store_true", help="Load generator_ema.pth and generate a fresh 128x128 grid.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.generate_only:
        device, _, _ = setup_environment()
        mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
        ema_gen = Generator().to(device, memory_format=mem_fmt)
        disc = Discriminator().to(device, memory_format=mem_fmt)
        weights_path = os.path.join(CHECKPOINT_DIR, "generator_ema.pth")
        disc_path = os.path.join(CHECKPOINT_DIR, "discriminator.pth")
        if safe_load_generator_weights(ema_gen, weights_path, device):
            use_disc = None
            if os.path.exists(disc_path):
                d_payload = torch.load(disc_path, map_location=device, weights_only=False)
                d_sd = d_payload["state_dict"] if isinstance(d_payload, dict) and "state_dict" in d_payload else d_payload
                if is_state_dict_compatible(disc, d_sd):
                    disc.load_state_dict(d_sd)
                    use_disc = disc
            out_file = os.path.join(GENERATED_DIR, f"generated_{args.num_cats}_cats.png")
            generate_cats(
                ema_gen,
                device=device,
                num_cats=args.num_cats,
                grid_cols=args.grid_cols,
                truncation=args.truncation,
                out_path=out_file,
                show=False,
                discriminator=use_disc,
            )
        else:
            print("Please train the 128x128 model first before running --generate-only.")
    else:
        train_gan(
            epochs=args.epochs,
            num_samples=args.num_cats,
            grid_cols=args.grid_cols,
            smoke_test=args.smoke_test,
            resume=not args.fresh,
        )
