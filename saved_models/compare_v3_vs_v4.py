"""1-Click Side-by-Side Comparison Demo: CatGAN v3 (FastGAN-ResNet) vs CatGAN v4 (StyleGAN2)."""

import os
import subprocess
import sys

import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.join(HERE, "v3_fastgan_128x128")
V4_DIR = os.path.join(HERE, "v4_stylegan2_128x128")

sys.path.insert(0, V3_DIR)
sys.path.insert(0, V4_DIR)

import demo_v3  # noqa: E402
import demo_v4  # noqa: E402


def main() -> None:
    print("=== Generating 49 cats from Saved Model v3 (FastGAN-ResNet, Epoch 200) ===")
    p3 = demo_v3.run_demo(num_cats=49, grid_cols=7)

    print("\n=== Generating 49 cats from Saved Model v4 (StyleGAN2, Epoch 250) ===")
    p4 = demo_v4.run_demo(num_cats=49, grid_cols=7)

    fig, axes = plt.subplots(1, 2, figsize=(20, 10.5))
    axes[0].imshow(Image.open(p3))
    axes[0].set_title("CatGAN v3 — FastGAN-ResNet (128x128, Epoch 200)", fontsize=14, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(Image.open(p4))
    axes[1].set_title("CatGAN v4 — StyleGAN2 (128x128, Epoch 250)", fontsize=14, fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    out_cmp = os.path.join(HERE, "v3_vs_v4_comparison.png")
    plt.savefig(out_cmp, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved side-by-side comparison -> {out_cmp}")
    subprocess.run(["code", out_cmp], shell=True, check=False)


if __name__ == "__main__":
    main()
