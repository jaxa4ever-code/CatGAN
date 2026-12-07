---
title: CatGAN v4
emoji: 🐱
colorFrom: yellow
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
short_description: Photorealistic 128x128 cat synthesis with StyleGAN2 (v4)
---

# CatGAN v4 — StyleGAN2 `128×128` Cat Generator

Interactive demo of **CatGAN v4**, a StyleGAN2-style generative adversarial network trained for 250 epochs on AFHQ-Cat (`128×128`) using EMA weights and layer-selective truncation.

## Controls
- **Output Layout**: Generate a single portrait (`1×1`) or a grid up to `7×7` (49 cats).
- **Seed**: Lock a seed to reproduce or tweak the same cat(s), or randomize for fresh breeds.
- **Pose Truncation (`psi_pose`)**: Controls coarse structure, symmetry, and head pose (layers `0..cutoff-1`).
- **Coat & Color Truncation (`psi_color`)**: Controls fur color, markings, and texture vibrancy (layers `cutoff..10`).
