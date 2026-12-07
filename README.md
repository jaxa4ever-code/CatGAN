# CatGAN — Photorealistic `128×128` Cat Synthesis (`StyleGAN2 v4` & `FastGAN v3`)

[![Live Demo on Hugging Face Spaces](https://img.shields.io/badge/🤗%20Live%20Demo-CatGAN%20v4%20on%20HF%20Spaces-yellow?style=for-the-badge)](https://huggingface.co/spaces/jaxa4ever/catgan-v4)

> **Try CatGAN v4 Live in Your Browser (No Setup Required):**
> - **Hugging Face Space:** https://huggingface.co/spaces/jaxa4ever/catgan-v4
> - **Direct Fullscreen App:** https://jaxa4ever-catgan-v4.static.hf.space/
> - **Deployed ONNX Model:** [`catgan_v4.onnx`](https://huggingface.co/spaces/jaxa4ever/catgan-v4/blob/main/catgan_v4.onnx) (runs 100% client-side via ONNX Runtime Web — WebGPU / WebAssembly)

Deep generative adversarial modeling project synthesizing vivid, symmetrical, breed-diverse `128×128` cat portraits from 128-D Gaussian noise on CUDA (`bfloat16` Tensor Cores).

---

## Project Directory Hierarchy

```text
CatGAN/
├── src/                                    # Core Model Architectures & Training Pipelines
│   ├── __init__.py
│   ├── catgan_v4.py                        # Latest Model v4: StyleGAN2 (128x128, 17.18M params)
│   └── catgan_v3.py                        # Model v3: FastGAN-ResNet + RAM-Cached Dataset Loader
│
├── deploy/                                 # Production Deployment Packages & Live Demo Gallery
│   ├── hf_static_space/                    # Live HF Static Space (ONNX Runtime Web: WebGPU/WASM)
│   ├── hf_space/                           # Gradio 6 Interactive Web UI Package
│   └── demo_gallery/                       # Deployed App Screenshots & Synthesized Samples
│
├── notebooks/                              # Interactive Jupyter Notebooks
│   ├── CatGAN.ipynb                        # Main Exploration & Experimentation Notebook
│   ├── Demo_CatGAN_v4_Saved.ipynb          # 1-Click Saved StyleGAN2 (v4) Demo (Zero Training)
│   ├── Demo_CatGAN_v3_Saved.ipynb          # 1-Click Saved FastGAN-ResNet (v3) Demo (Zero Training)
│   └── CatGAN_v4_Training.ipynb            # Full 8-Step StyleGAN2 (v4) Training & Generation
│
├── saved_models/                           # Read-Only Protected Frozen Model Releases
│   ├── compare_v3_vs_v4.py                 # Live Side-by-Side v3 vs v4 Comparison Script
│   ├── v3_vs_v4_comparison.png             # Side-by-Side Output Preview
│   ├── v3_fastgan_128x128/                 # Frozen v3 Release (Epoch 200 & 120 + Demo + Samples)
│   └── v4_stylegan2_128x128/               # Frozen v4 Release (Epoch 250 + ep050..250 + Demo)
│
├── outputs/                                # Training Artifacts, Cached Dataset & Archived Models
│   ├── dataset/                            # Local HuggingFace Cache (AFHQ-Cat-128x128, 5,653 cats)
│   ├── v4_stylegan2/                       # Active v4 Checkpoints, Epoch Grids & Loss Curves
│   │   ├── checkpoints/
│   │   ├── generated/
│   │   └── results/
│   ├── v3_fastgan/                         # Active v3 Checkpoints, Epoch Grids & Loss Curves
│   │   ├── checkpoints/
│   │   ├── generated/
│   │   └── results/
│   └── archive_legacy/                     # Archived Early 64x64 / v1-v2 Experiments
│
├── presentation/                           # Project Presentation & Figure Builders
│   ├── CatGAN_v4_Presentation.pptx         # 12-Slide Widescreen Project Presentation
│   ├── slides_preview/                     # Rendered Slide Previews (slide_01..12.png)
│   ├── assets/                             # High-DPI Statistical Charts & Multi-Scale Figures
│   └── scripts/                            # Reproducible Chart & PPTX Generators
│       ├── build_visuals.py
│       └── build_presentation.py
│
├── .vscode/                                # 1-Click VS Code Run & Debug Configurations
├── .gitattributes                          # Git LFS Rules for >100MB Training Checkpoints
├── .gitignore                              # Clean Git Ignore Rules
├── requirements.txt                        # Python + CUDA 12.8+ Dependencies
└── README.md                               # Project Documentation
```

---

## Quick Start & 1-Click Demonstrations (Zero Training Required)

### Option A: VS Code Run & Debug (`Ctrl+Shift+D` → Green `▶` Button)
1. **`1-Click Demo: CatGAN v4 (StyleGAN2 - 49 Cats)`** — Generates 49 vivid `128×128` cats from locked `v4` weights in ~2 seconds and opens the result in VS Code.
2. **`1-Click Demo: CatGAN v3 (FastGAN-ResNet - 49 Cats)`** — Generates 49 `128×128` cats from locked `v3` weights.
3. **`1-Click Demo: Compare v3 vs v4 Side-by-Side`** — Runs both models live and opens a side-by-side comparison grid.
4. **`Generate 49 Cats: Active Model v4 (src/catgan_v4.py)`** — Generates a fresh 49-cat grid into `outputs/v4_stylegan2/generated/`.

### Option B: Standalone Demo Notebooks (`notebooks/`)
- Open `notebooks/Demo_CatGAN_v4_Saved.ipynb` or `notebooks/Demo_CatGAN_v3_Saved.ipynb` and click **`Run All`**.

### Option C: Command Line
```powershell
# Generate 49 fresh cats from CatGAN v4 (zero training)
.\.venv\Scripts\python.exe src\catgan_v4.py --generate-only

# Run standalone frozen v4 release demo
.\.venv\Scripts\python.exe saved_models\v4_stylegan2_128x128\demo_v4.py

# Rebuild presentation charts and CatGAN_v4_Presentation.pptx
.\.venv\Scripts\python.exe presentation\scripts\build_visuals.py
.\.venv\Scripts\python.exe presentation\scripts\build_presentation.py
```

---

## Protected Model Backups (`saved_models/`)
All `.pth` weight & bias checkpoints inside `saved_models/` are **Read-Only locked** so finished `Epoch 250` (`v4`) and `Epoch 200` (`v3`) releases can never be accidentally overwritten during new experiments.
