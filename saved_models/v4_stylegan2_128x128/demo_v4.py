"""Standalone 1-Click No-Training Demo for Saved CatGAN v4 (StyleGAN2 128x128, Epoch 250).

Loads read-only frozen weights & biases from saved_models/v4_stylegan2_128x128/checkpoints/
and generates a vivid color-diverse 7x7 (49-cat) grid in ~2 seconds with zero training.
"""

import argparse
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import catgan_v4_frozen as v4  # noqa: E402

CKPT_DIR = os.path.join(HERE, "checkpoints")
OUT_DIR = os.path.join(HERE, "sample_outputs")


def run_demo(
    num_cats: int = 49,
    grid_cols: int = 7,
    psi_pose: float = 0.75,
    psi_color: float = 1.10,
    cutoff: int = 6,
    open_in_vscode: bool = False,
) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    gpu_label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[CatGAN v4 - StyleGAN2 128x128] Running on {device} ({gpu_label})")

    ema_gen = v4.Generator().to(device).eval()
    disc = None

    ema_path = os.path.join(CKPT_DIR, "generator_ema.pth")
    disc_path = os.path.join(CKPT_DIR, "discriminator.pth")

    ck_ema = torch.load(ema_path, map_location=device, weights_only=False)
    ema_gen.load_state_dict(ck_ema["state_dict"])

    if os.path.exists(disc_path):
        ck_d = torch.load(disc_path, map_location=device, weights_only=False)
        disc = v4.Discriminator().to(device).eval()
        disc.load_state_dict(ck_d["state_dict"])

    g_params = sum(p.numel() for p in ema_gen.parameters())
    d_params = sum(p.numel() for p in disc.parameters()) if disc is not None else 0
    print(f"Loaded locked Epoch 250 weights | Generator: {g_params:,} params | Discriminator: {d_params:,} params")

    out_path = os.path.join(OUT_DIR, f"demo_v4_{num_cats}_cats.png")
    v4.sample_grid(
        ema_gen,
        device,
        n=num_cats,
        cols=grid_cols,
        psi=psi_pose,
        psi_color=psi_color,
        cutoff=cutoff,
        path=out_path,
        amp=amp_dtype,
        discriminator=disc,
    )
    print(f"Saved {num_cats}-cat ({grid_cols}x{num_cats // grid_cols}) StyleGAN2 grid -> {out_path}")

    if open_in_vscode:
        subprocess.run(["code", out_path], shell=True, check=False)

    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="1-Click Demo for Saved CatGAN v4 (StyleGAN2 128x128)")
    ap.add_argument("--num-cats", type=int, default=49)
    ap.add_argument("--grid-cols", type=int, default=7)
    ap.add_argument("--open-image", action="store_true", help="Open the generated PNG in VS Code automatically")
    args = ap.parse_args()
    run_demo(num_cats=args.num_cats, grid_cols=args.grid_cols, open_in_vscode=args.open_image)
