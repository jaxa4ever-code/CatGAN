"""CatGAN v4 (StyleGAN2 128x128) — Interactive Hugging Face Spaces Gradio App."""

import os
import random
import time
from typing import Tuple

import gradio as gr
import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid

from model import Z_DIM, load_generator

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.environ.get(
    "CATGAN_WEIGHTS_PATH",
    os.path.join(HERE, "weights", "generator_ema.pth"),
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = (
    torch.bfloat16
    if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported())
    else torch.float32
)
USE_AMP = DEVICE.type == "cuda"

GENERATOR = load_generator(WEIGHTS_PATH, DEVICE)
NUM_PARAMS = sum(p.numel() for p in GENERATOR.parameters())
DEVICE_LABEL = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"

GRID_CHOICES = {
    "Single Cat (1×1)": (1, 1),
    "Grid 2×2 (4 cats)": (4, 2),
    "Grid 3×3 (9 cats)": (9, 3),
    "Grid 4×4 (16 cats)": (16, 4),
    "Grid 5×5 (25 cats)": (25, 5),
    "Grid 7×7 (49 cats)": (49, 7),
}

UPSCALE_CHOICES = {
    "1× (128×128 native)": 1,
    "2× (256×256)": 2,
    "4× (512×512)": 4,
}


def tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    """Convert a [3, H, W] tensor in [-1, 1] to a PIL RGB Image."""
    arr = (img_tensor.clamp(-1.0, 1.0) * 0.5 + 0.5).mul(255.0).round().byte()
    arr = arr.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, mode="RGB")


@torch.no_grad()
def generate_cats(
    layout_label: str,
    seed: int,
    randomize_seed: bool,
    psi_pose: float,
    psi_color: float,
    cutoff: int,
    noise_scale: float,
    single_upscale_label: str,
) -> Tuple[Image.Image, int, str]:
    t0 = time.perf_counter()

    if randomize_seed:
        used_seed = random.randint(0, 2**31 - 1)
    else:
        used_seed = int(seed)

    num_cats, cols = GRID_CHOICES[layout_label]
    rng = torch.Generator(device=DEVICE).manual_seed(used_seed)

    z_pose = torch.randn((num_cats, Z_DIM), generator=rng, device=DEVICE)
    z_color = torch.randn((num_cats, Z_DIM), generator=rng, device=DEVICE)

    batch_size = 16 if DEVICE.type == "cuda" else 8
    outputs = []
    for zp, zc in zip(z_pose.split(batch_size), z_color.split(batch_size)):
        with torch.amp.autocast("cuda", enabled=USE_AMP, dtype=AMP_DTYPE):
            imgs = GENERATOR(
                zp,
                psi=float(psi_pose),
                z_color=zc,
                psi_color=float(psi_color),
                truncation_cutoff=int(cutoff),
                noise_scale=float(noise_scale),
                rng=rng,
            )
            outputs.append(imgs.float().clamp(-1.0, 1.0).cpu())

    all_imgs = torch.cat(outputs, dim=0)

    if num_cats == 1:
        pil_img = tensor_to_pil(all_imgs[0])
        scale = UPSCALE_CHOICES.get(single_upscale_label, 4)
        if scale > 1:
            pil_img = pil_img.resize(
                (pil_img.width * scale, pil_img.height * scale),
                resample=Image.Resampling.BICUBIC,
            )
    else:
        grid = make_grid(
            all_imgs,
            nrow=cols,
            padding=4,
            normalize=False,
            pad_value=-1.0,
        )
        pil_img = tensor_to_pil(grid)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    status = (
        f"Generated **{num_cats}** cat{'s' if num_cats > 1 else ''} in **{elapsed_ms:.0f} ms** "
        f"on `{DEVICE_LABEL}` | Seed: `{used_seed}` | "
        f"`psi_pose={psi_pose:.2f}`, `psi_color={psi_color:.2f}`, `cutoff={int(cutoff)}`"
    )
    return pil_img, used_seed, status


def apply_preset(name: str):
    presets = {
        "balanced": (0.75, 1.10, 6, 0.55),
        "clean": (0.55, 0.90, 6, 0.35),
        "diverse": (0.95, 1.30, 5, 0.75),
    }
    return presets[name]


CUSTOM_CSS = """
.catgan-header {
    text-align: center;
    margin-bottom: 0.75rem;
}
.catgan-header h1 {
    margin-bottom: 0.25rem;
}
.catgan-meta {
    opacity: 0.8;
    font-size: 0.92rem;
}
"""

with gr.Blocks(title="CatGAN v4 — StyleGAN2 128×128") as demo:
    gr.HTML(
        f"""
        <div class="catgan-header">
            <h1>🐱 CatGAN v4 — Photorealistic Cat Synthesis</h1>
            <p class="catgan-meta">
                StyleGAN2 (128×128, Epoch 250 EMA • {NUM_PARAMS / 1e6:.2f}M Generator params • Trained on AFHQ-Cat)
            </p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=320):
            layout = gr.Dropdown(
                choices=list(GRID_CHOICES.keys()),
                value="Grid 3×3 (9 cats)",
                label="Output Layout",
            )

            with gr.Row():
                seed_input = gr.Number(
                    value=42,
                    precision=0,
                    label="Seed",
                    info="Uncheck Randomize to reproduce exact cats",
                )
                randomize_cb = gr.Checkbox(
                    value=True,
                    label="Randomize seed",
                )

            psi_pose = gr.Slider(
                minimum=0.30,
                maximum=1.20,
                value=0.75,
                step=0.05,
                label="Pose & Structure Truncation (psi_pose)",
                info="Lower = cleaner symmetry; higher = wilder poses",
            )
            psi_color = gr.Slider(
                minimum=0.50,
                maximum=1.50,
                value=1.10,
                step=0.05,
                label="Coat & Color Truncation (psi_color)",
                info="Higher = richer coat variety & vivid colors",
            )

            with gr.Row():
                preset_balanced = gr.Button("Vivid & Balanced", size="sm")
                preset_clean = gr.Button("Ultra-Clean", size="sm")
                preset_diverse = gr.Button("Wild & Diverse", size="sm")

            with gr.Accordion("Advanced Style Controls", open=False):
                cutoff = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=6,
                    step=1,
                    label="Style Cutoff Layer",
                    info="Layers < cutoff use psi_pose; layers >= cutoff use psi_color",
                )
                noise_scale = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.55,
                    step=0.05,
                    label="Stochastic Fur/Whisker Noise Scale",
                )
                single_upscale = gr.Radio(
                    choices=list(UPSCALE_CHOICES.keys()),
                    value="4× (512×512)",
                    label="Single-Cat Display Scale",
                )

            generate_btn = gr.Button("✨ Generate Cats", variant="primary", size="lg")

        with gr.Column(scale=2):
            output_image = gr.Image(
                label="Synthesized Cats",
                type="pil",
                format="png",
                height=520,
            )
            status_md = gr.Markdown()

    inputs = [
        layout,
        seed_input,
        randomize_cb,
        psi_pose,
        psi_color,
        cutoff,
        noise_scale,
        single_upscale,
    ]
    outputs = [output_image, seed_input, status_md]

    generate_btn.click(fn=generate_cats, inputs=inputs, outputs=outputs)

    preset_balanced.click(
        fn=lambda: apply_preset("balanced"),
        outputs=[psi_pose, psi_color, cutoff, noise_scale],
    )
    preset_clean.click(
        fn=lambda: apply_preset("clean"),
        outputs=[psi_pose, psi_color, cutoff, noise_scale],
    )
    preset_diverse.click(
        fn=lambda: apply_preset("diverse"),
        outputs=[psi_pose, psi_color, cutoff, noise_scale],
    )

    demo.load(
        fn=lambda: generate_cats("Grid 3×3 (9 cats)", 42, False, 0.75, 1.10, 6, 0.55, "4× (512×512)"),
        outputs=outputs,
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), css=CUSTOM_CSS)
