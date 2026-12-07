"""Generate 5 minimal, clean, pure-black (#000000) figures for CatGAN v4 presentation."""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from datasets import load_dataset

HERE_DIR = os.path.dirname(os.path.abspath(__file__))
PRES_DIR = os.path.abspath(os.path.join(HERE_DIR, ".."))
ROOT = os.path.abspath(os.path.join(PRES_DIR, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "saved_models", "v3_fastgan_128x128"))
sys.path.insert(0, os.path.join(ROOT, "saved_models", "v4_stylegan2_128x128"))

import catgan_v4_frozen as v4
import catgan_v3_frozen as v3

OUT_DIR = os.path.join(PRES_DIR, "assets")
os.makedirs(OUT_DIR, exist_ok=True)

# Clean minimalist palette on pure black
BLACK = "#000000"
WHITE = "#FFFFFF"
LIGHT_GRAY = "#B8B8B8"
MID_GRAY = "#666666"
DARK_GRAY = "#262626"
STEEL = "#7FA6C9"  # Single restrained secondary line color for 2-line plots

plt.rcParams.update({
    "figure.facecolor": BLACK,
    "axes.facecolor": BLACK,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": LIGHT_GRAY,
    "text.color": WHITE,
    "xtick.color": LIGHT_GRAY,
    "ytick.color": LIGHT_GRAY,
    "grid.color": "#1F1F1F",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.family": "sans-serif",
})


def crop_grid_cell(grid_img: Image.Image, row: int, col: int, cols: int = 7, cell_size: int = 128) -> np.ndarray:
    w_tot, _ = grid_img.size
    pad = round((w_tot - cols * cell_size) / (cols + 1))
    x = pad + col * (cell_size + pad)
    y = pad + row * (cell_size + pad)
    return np.asarray(grid_img.crop((x, y, x + cell_size, y + cell_size)))


def tensor_to_img(t: torch.Tensor) -> np.ndarray:
    x = (t.detach().float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()
    return (x * 255.0).round().astype(np.uint8)


def style_clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")


def main():
    # Remove old busy assets first
    for f in os.listdir(OUT_DIR):
        if f.endswith(".png"):
            os.remove(os.path.join(OUT_DIR, f))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck_full = torch.load(
        os.path.join(ROOT, "outputs", "v4_stylegan2", "checkpoints", "latest_checkpoint.pth"),
        map_location=device, weights_only=False,
    )
    G4 = v4.Generator().to(device).eval()
    G4.load_state_dict(ck_full["G_ema"])
    D4 = v4.Discriminator().to(device).eval()
    D4.load_state_dict(ck_full["D"])
    G_losses = np.array(ck_full["G_losses"], dtype=np.float64)
    D_losses = np.array(ck_full["D_losses"], dtype=np.float64)

    ck_v3 = torch.load(
        os.path.join(ROOT, "saved_models", "v3_fastgan_128x128", "checkpoints", "generator_ema.pth"),
        map_location=device, weights_only=False,
    )
    G3 = v3.Generator().to(device).eval()
    G3.load_state_dict(ck_v3["state_dict"] if "state_dict" in ck_v3 else ck_v3)

    ds = load_dataset("luethan2025/AFHQ-Cat-128x128", cache_dir=os.path.join(ROOT, "outputs", "dataset"))["train"]

    # ------------------------------------------------------------------
    # 1. DATASET: Simple 3x3 real sample grid (borderless on pure black)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(ds), size=9, replace=False)
    fig, axes = plt.subplots(3, 3, figsize=(5.2, 5.2), facecolor=BLACK)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.04, hspace=0.04)
    for ax, idx in zip(axes.flat, idxs):
        im = ds[int(idx)]["image"].convert("RGB").resize((128, 128))
        ax.imshow(np.asarray(im))
        ax.axis("off")
    plt.savefig(os.path.join(OUT_DIR, "dataset_samples.png"), dpi=200, facecolor=BLACK)
    plt.close()

    # ------------------------------------------------------------------
    # 2. METHODOLOGY: Clean Parameter Breakdown Bar Chart (White & Gray)
    # ------------------------------------------------------------------
    stages = ["Mapping MLP", "4x4 Stem/Head", "8x8 Block", "16x16 Block", "32x32 Block", "64x64 Block", "128x128 Block"]
    g_m = np.array([0.36, 1.53, 2.95, 1.71, 0.94, 0.35, 0.11])
    d_m = np.array([0.00, 3.69, 2.80, 1.57, 0.82, 0.27, 0.07])

    fig, ax = plt.subplots(figsize=(6.2, 4.4), facecolor=BLACK)
    plt.subplots_adjust(left=0.25, right=0.95, top=0.88, bottom=0.14)
    style_clean_axes(ax)
    y = np.arange(len(stages))
    h = 0.36
    ax.barh(y - h / 2, g_m, height=h, color=WHITE, label="Generator (7.95M)")
    ax.barh(y + h / 2, d_m, height=h, color=MID_GRAY, label="Discriminator (9.23M)")
    ax.set_yticks(y)
    ax.set_yticklabels(stages, fontsize=9.5, color=LIGHT_GRAY)
    ax.invert_yaxis()
    ax.set_xlabel("Parameters (Millions)", fontsize=9.5)
    ax.set_title("Network Parameters by Scale", fontsize=11.5, fontweight="bold", color=WHITE, loc="left", pad=12)
    ax.grid(True, axis="x", alpha=0.5)
    ax.legend(frameon=False, fontsize=9, labelcolor=LIGHT_GRAY, loc="lower right")
    plt.savefig(os.path.join(OUT_DIR, "params_chart.png"), dpi=200, facecolor=BLACK)
    plt.close()

    # ------------------------------------------------------------------
    # 3. NOISE TO OUTPUT: Single clean 1-row progression (5 stages)
    # ------------------------------------------------------------------
    torch.manual_seed(108)
    zp = torch.randn(24, 128, device=device)
    zc = torch.randn(24, 128, device=device)
    with torch.no_grad():
        c_imgs = G4(zp, psi=0.72, z_color=zc, psi_color=1.08, truncation_cutoff=6, noise_scale=0.55).clamp(-1, 1)
        scores = D4(c_imgs)
        pick = int(torch.argmax(scores).item())
        zp1, zc1 = zp[pick:pick + 1], zc[pick:pick + 1]

        w_raw = G4.mapping(zp1)
        wc_raw = G4.mapping(zc1)
        w_avg = G4.w_avg.to(w_raw.dtype)
        ws = torch.cat([
            (w_avg + 0.72 * (w_raw - w_avg)).unsqueeze(1).repeat(1, 6, 1),
            (w_avg + 1.08 * (wc_raw - w_avg)).unsqueeze(1).repeat(1, G4.num_ws - 6, 1),
        ], dim=1)
        x = G4.const.to(ws.dtype)
        x = G4.conv4(x, ws[:, 0], noise_scale=0.55)
        rgb = G4.rgb4(x, ws[:, 0])
        pyr = {4: rgb[0].clone()}
        i = 1
        for res, blk in zip([8, 16, 32, 64, 128], G4.blocks):
            x, rgb = blk(x, ws[:, i], ws[:, i + 1], rgb, noise_scale=0.55)
            pyr[res] = rgb[0].clone()
            i += 2

    fig, axes = plt.subplots(1, 5, figsize=(11.2, 2.55), facecolor=BLACK)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.04, wspace=0.12)

    z_vis = zp1[0].cpu().numpy().reshape(16, 8)
    axes[0].imshow(z_vis, cmap="gray", vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest")
    axes[0].set_title("1. Noise z (128-D)", fontsize=10, color=LIGHT_GRAY, pad=8)

    stage_specs = [(4, "2. 4x4 Stem"), (16, "3. 16x16 Structure"), (64, "4. 64x64 Fur"), (128, "5. 128x128 Output")]
    for ax, (res, label) in zip(axes[1:], stage_specs):
        t = pyr[res]
        if res < 32:
            mn, mx = t.min(), t.max()
            arr = (((t - mn) / (mx - mn + 1e-6)).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        else:
            arr = tensor_to_img(t)
        ax.imshow(arr, interpolation="nearest")
        ax.set_title(label, fontsize=10, color=WHITE if res == 128 else LIGHT_GRAY,
                     fontweight="bold" if res == 128 else "normal", pad=8)

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#333333")
            sp.set_linewidth(0.8)

    plt.savefig(os.path.join(OUT_DIR, "noise_to_cat.png"), dpi=200, facecolor=BLACK)
    plt.close()

    # ------------------------------------------------------------------
    # 4. LOSS CURVE: Clean minimal 2-line chart on pure black
    # ------------------------------------------------------------------
    epochs_x = np.arange(1, len(G_losses) + 1)
    fig, ax = plt.subplots(figsize=(6.6, 4.3), facecolor=BLACK)
    plt.subplots_adjust(left=0.11, right=0.96, top=0.88, bottom=0.14)
    style_clean_axes(ax)

    ax.plot(epochs_x, G_losses, color=WHITE, lw=1.6, label=f"Generator Loss (final: {G_losses[-1]:.2f})")
    ax.plot(epochs_x, D_losses, color=STEEL, lw=1.6, label=f"Discriminator Loss (final: {D_losses[-1]:.2f})")
    ax.axvline(188, color="#444444", linestyle="--", lw=1.0)
    ax.text(185, 3.6, "Cosine LR decay (ep 188)", fontsize=8.5, color=LIGHT_GRAY, ha="right")

    ax.set_xlim(1, 250)
    ax.set_ylim(0, 4.5)
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Logistic Loss", fontsize=9.5)
    ax.set_title("Training Loss Over 250 Epochs", fontsize=11.5, fontweight="bold", color=WHITE, loc="left", pad=12)
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False, fontsize=9, labelcolor=LIGHT_GRAY, loc="upper right")
    plt.savefig(os.path.join(OUT_DIR, "loss_curve_clean.png"), dpi=200, facecolor=BLACK)
    plt.close()

    # ------------------------------------------------------------------
    # 5. RESULTS: Clean 4x4 generated cat grid (borderless on black)
    # ------------------------------------------------------------------
    grid49 = Image.open(os.path.join(ROOT, "outputs", "v4_stylegan2", "generated", "generated_49_cats.png")).convert("RGB")
    picks = [
        (0, 0), (0, 2), (0, 4), (0, 6),
        (1, 0), (1, 2), (1, 3), (1, 5),
        (2, 2), (2, 3), (3, 2), (3, 4),
        (4, 3), (4, 6), (6, 0), (6, 4),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(5.5, 5.5), facecolor=BLACK)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.04, hspace=0.04)
    for ax, (r, c) in zip(axes.flat, picks):
        ax.imshow(crop_grid_cell(grid49, r, c))
        ax.axis("off")
    plt.savefig(os.path.join(OUT_DIR, "results_grid_4x4.png"), dpi=200, facecolor=BLACK)
    plt.close()

    # ------------------------------------------------------------------
    # 6. EVALUATION: Simple minimal bar chart comparing v3 vs v4 vs Real
    # ------------------------------------------------------------------
    N_EVAL = 192
    real_idx = rng.choice(len(ds), size=N_EVAL, replace=False)
    real_np = np.stack([np.asarray(ds[int(i)]["image"].convert("RGB").resize((128, 128))) for i in real_idx])
    real_t = (torch.from_numpy(real_np).permute(0, 3, 1, 2).float() / 127.5 - 1.0).to(device)

    with torch.no_grad():
        v4_imgs = v4.sample_grid(G4, device, n=N_EVAL, cols=8, psi=0.75, psi_color=1.10, cutoff=6, discriminator=D4).to(device)
        z3 = torch.randn(N_EVAL, 128, device=device).clamp(-1.8, 1.8)
        v3_imgs = torch.cat([G3(zb).float().clamp(-1, 1) for zb in z3.split(32)], dim=0)

        s_real = D4(real_t).cpu().numpy()
        s_v4 = D4(v4_imgs).cpu().numpy()
        s_v3 = D4(v3_imgs).cpu().numpy()

        def calc(x_b, logits):
            prob = float((1.0 / (1.0 + np.exp(-logits))).mean() * 100.0)
            passed = float((logits >= -0.5).mean() * 100.0)
            crop_f = F.adaptive_avg_pool2d(x_b[:, :, 28:100, 24:104], 8)
            sym = float((1.0 - 0.5 * (crop_f - crop_f.flip(-1)).abs().mean().item()) * 100.0)
            return [prob, passed, sym]

        m_v3 = calc(v3_imgs, s_v3)
        m_v4 = calc(v4_imgs, s_v4)
        m_re = calc(real_t, s_real)

    fig, ax = plt.subplots(figsize=(6.0, 4.2), facecolor=BLACK)
    plt.subplots_adjust(left=0.12, right=0.96, top=0.86, bottom=0.16)
    style_clean_axes(ax)

    labels = ["Mean Critic\nConfidence", "Realism Pass\nRate (D >= -0.5)", "Facial\nSymmetry"]
    xm = np.arange(len(labels))
    wb = 0.24
    b1 = ax.bar(xm - wb, m_v3, width=wb, color="#4A4A4A", label="v3 (FastGAN)")
    b2 = ax.bar(xm, m_v4, width=wb, color=WHITE, label="v4 (StyleGAN2)")
    b3 = ax.bar(xm + wb, m_re, width=wb, color=STEEL, label="Real Dataset")

    ax.set_ylim(0, 118)
    ax.set_xticks(xm)
    ax.set_xticklabels(labels, fontsize=9.2, color=LIGHT_GRAY)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_title("Model v3 vs. v4 Quantitative Evaluation", fontsize=11.5, fontweight="bold", color=WHITE, loc="left", pad=12)
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(frameon=False, fontsize=8.8, labelcolor=LIGHT_GRAY, loc="upper left")

    for grp in (b1, b2, b3):
        for bar in grp:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.8, f"{hv:.0f}%",
                    ha="center", fontsize=8, color=LIGHT_GRAY)

    plt.savefig(os.path.join(OUT_DIR, "eval_comparison.png"), dpi=200, facecolor=BLACK)
    plt.close()
    print("Minimal pure-black visuals generated successfully.")


if __name__ == "__main__":
    main()
