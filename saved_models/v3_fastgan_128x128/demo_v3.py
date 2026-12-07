"""Standalone 1-Click No-Training Demo for Saved CatGAN v3 (128x128 FastGAN-ResNet, Epoch 200).

Loads read-only frozen weights & biases from saved_models/v3_fastgan_128x128/checkpoints/
and generates a 7x7 (49-cat) color-diverse image grid in <2 seconds with zero training.
"""

import argparse
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import catgan_v3_frozen as v3  # noqa: E402

CKPT_DIR = os.path.join(HERE, "checkpoints")
OUT_DIR = os.path.join(HERE, "sample_outputs")


def run_demo(
    num_cats: int = 49,
    grid_cols: int = 7,
    show: bool = False,
    open_in_vscode: bool = False,
) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format

    gpu_label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[CatGAN v3 - FastGAN-ResNet 128x128] Running on {device} ({gpu_label})")

    ema_gen = v3.Generator().to(device, memory_format=mem_fmt).eval()
    disc = v3.Discriminator().to(device, memory_format=mem_fmt).eval()

    ema_path = os.path.join(CKPT_DIR, "generator_ema.pth")
    disc_path = os.path.join(CKPT_DIR, "discriminator.pth")

    if not v3.safe_load_generator_weights(ema_gen, ema_path, device):
        raise RuntimeError(f"Failed to load saved EMA generator at {ema_path}")

    use_disc = None
    if os.path.exists(disc_path):
        d_payload = torch.load(disc_path, map_location=device, weights_only=False)
        d_sd = d_payload["state_dict"] if isinstance(d_payload, dict) and "state_dict" in d_payload else d_payload
        disc.load_state_dict(d_sd)
        use_disc = disc

    g_params = sum(p.numel() for p in ema_gen.parameters())
    d_params = sum(p.numel() for p in disc.parameters())
    print(f"Loaded locked Epoch 200 weights | Generator: {g_params:,} params | Discriminator: {d_params:,} params")

    out_path = os.path.join(OUT_DIR, f"demo_v3_{num_cats}_cats.png")
    v3.generate_cats(
        ema_gen,
        device=device,
        num_cats=num_cats,
        grid_cols=grid_cols,
        truncation=1.6,
        out_path=out_path,
        show=show,
        discriminator=use_disc,
    )
    print(f"Demo complete! Saved -> {out_path}")

    if open_in_vscode:
        subprocess.run(["code", out_path], shell=True, check=False)

    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="1-Click Demo for Saved CatGAN v3 (FastGAN-ResNet 128x128)")
    ap.add_argument("--num-cats", type=int, default=49)
    ap.add_argument("--grid-cols", type=int, default=7)
    ap.add_argument("--open-image", action="store_true", help="Open the generated PNG in VS Code automatically")
    args = ap.parse_args()
    run_demo(num_cats=args.num_cats, grid_cols=args.grid_cols, open_in_vscode=args.open_image)
