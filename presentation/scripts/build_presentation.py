"""Build a clean, minimalist, pure-black (#000000) 11-slide PowerPoint presentation."""

import os
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PRES_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ASSETS_DIR = os.path.join(PRES_DIR, "assets")
OUT_PPTX = os.path.join(PRES_DIR, "CatGAN_v4_Presentation.pptx")

SLIDE_W = 13.333
SLIDE_H = 7.500

# Strict minimalist monochrome palette
C_BLACK = RGBColor(0x00, 0x00, 0x00)
C_DARK = RGBColor(0x0C, 0x0C, 0x0C)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BODY = RGBColor(0xC8, 0xC8, 0xC8)
C_MUTED = RGBColor(0x7A, 0x7A, 0x7A)
C_LINE = RGBColor(0x28, 0x28, 0x28)
C_BORDER = RGBColor(0x40, 0x40, 0x40)

FONT = "Segoe UI"


def set_black_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = C_BLACK


def add_line(slide, x1, y1, x2, y2, color=C_LINE, width_pt=0.75):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    conn.shadow.inherit = False
    return conn


def add_box(slide, x, y, w, h, fill_color=C_DARK, border_color=C_BORDER, border_pt=0.8):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color and border_pt > 0:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_text(slide, x, y, w, h, text, size=14, color=C_WHITE, bold=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.25):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_points(slide, x, y, w, h, points, size=13.5, space_after=12):
    """Simple, clean human-readable bullet list without colorful prefixes."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0

    for idx, pt_item in enumerate(points):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.32
        if isinstance(pt_item, tuple):
            lead, rest = pt_item
            r1 = p.add_run()
            r1.text = "•  " + lead + " — "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = C_WHITE

            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT
            r2.font.size = Pt(size)
            r2.font.color.rgb = C_BODY
        else:
            r = p.add_run()
            r.text = "•  " + pt_item
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = C_BODY
    return tb


def add_picture_fit(slide, img_path, box_x, box_y, box_w, box_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    img_aspect = iw / ih
    box_aspect = box_w / box_h
    if img_aspect > box_aspect:
        w = box_w
        h = box_w / img_aspect
    else:
        h = box_h
        w = box_h * img_aspect
    px = box_x + (box_w - w) / 2.0
    py = box_y + (box_h - h) / 2.0
    return slide.shapes.add_picture(img_path, Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def add_header(slide, section, title, num, total):
    set_black_bg(slide)
    add_text(slide, 0.85, 0.52, 10.0, 0.28, section.upper(), size=9.5, color=C_MUTED, bold=True)
    add_text(slide, 0.85, 0.82, 11.6, 0.55, title, size=25, color=C_WHITE, bold=True)
    add_line(slide, 0.85, 1.48, 12.48, 1.48, color=C_LINE, width_pt=0.75)
    add_text(slide, 11.48, 6.95, 1.00, 0.25, f"{num} / {total}", size=9.5, color=C_MUTED, align=PP_ALIGN.RIGHT)


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]
    TOTAL = 11

    # =========================================================================
    # SLIDE 1: TITLE (Pure typography, minimal, zero clutter)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_black_bg(s1)
    add_text(s1, 1.10, 2.25, 11.0, 0.32, "GENERATIVE ADVERSARIAL NETWORKS PROJECT", size=10.5, color=C_MUTED, bold=True)
    add_text(s1, 1.10, 2.68, 11.0, 1.00, "CatGAN v4", size=54, color=C_WHITE, bold=True)
    add_text(s1, 1.10, 3.72, 9.5, 0.80,
             "128×128 Cat Face Synthesis with StyleGAN2 Architecture",
             size=20, color=C_BODY)
    add_line(s1, 1.10, 4.65, 4.20, 4.65, color=C_BORDER, width_pt=1.0)
    add_text(s1, 1.10, 4.92, 9.0, 0.60,
             "PyTorch  ·  CUDA bfloat16  ·  AFHQ-Cat Dataset (5,653 Images)",
             size=12, color=C_MUTED)

    # =========================================================================
    # SLIDE 2: INTRODUCTION & PROBLEM STATEMENT (Text only, two clean columns)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Introduction & Problem Statement", "Background and Generative Challenges", 2, TOTAL)

    add_text(s2, 0.85, 1.88, 5.3, 0.35, "Introduction", size=15, color=C_WHITE, bold=True)
    add_text(s2, 0.85, 2.32, 5.3, 3.60,
             "Generative Adversarial Networks (GANs) learn to map random latent noise into high-dimensional images through a minimax game between a Generator and a Discriminator.\n\n"
             "Synthesizing realistic cat faces at 128×128 resolution is demanding because human observers immediately notice slight asymmetries in eyes, ears, or fur texture.",
             size=13.5, color=C_BODY, line_spacing=1.38)

    add_line(s2, 6.55, 1.88, 6.55, 6.30, color=C_LINE, width_pt=0.75)

    add_text(s2, 6.95, 1.88, 5.5, 0.35, "Problem Statement", size=15, color=C_WHITE, bold=True)
    add_points(s2, 6.95, 2.32, 5.5, 4.20, [
        ("Latent entanglement", "Feeding raw Gaussian noise directly into convolutions couples pose, breed, and coat color."),
        ("Normalization artifacts", "BatchNorm introduces blotchy textures and washed-out color casts (observed in our earlier v3 model)."),
        ("Small-dataset overfitting", "With only 5,653 images, an unregularized discriminator memorizes real samples and destabilizes training."),
        ("Mode collapse", "Without diversity mechanisms, generators collapse toward repetitive orange/brown fur tones."),
    ], size=13, space_after=14)

    # =========================================================================
    # SLIDE 3: OBJECTIVES (Clean numbered list, zero boxes)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Objectives", "Project Goals", 3, TOTAL)

    objs = [
        ("01", "Eliminate BatchNorm & structural artifacts",
         "Build a StyleGAN2 generator using weight modulation/demodulation and multi-scale Skip-RGB outputs at 128×128 resolution."),
        ("02", "Disentangle facial pose from coat color",
         "Introduce a 6-layer Mapping Network (z → w) with style mixing so coarse head geometry and fine fur colors vary independently."),
        ("03", "Train stably on a small dataset (5,653 images)",
         "Prevent critic memorization using leak-free geometric augmentation (horizontal flip and reflection shift) plus Lazy R1 regularization."),
        ("04", "Achieve practical single-GPU training & fast inference",
         "Optimize training on a single laptop GPU via bfloat16 Tensor Cores and RAM tensor caching, with ~2-second 49-image generation."),
    ]
    for i, (num, head, body) in enumerate(objs):
        oy = 1.85 + i * 1.24
        add_text(s3, 0.85, oy, 0.65, 0.40, num, size=16, color=C_MUTED, bold=True)
        add_text(s3, 1.55, oy, 10.8, 0.35, head, size=15, color=C_WHITE, bold=True)
        add_text(s3, 1.55, oy + 0.36, 10.8, 0.60, body, size=12.5, color=C_BODY)
        if i < 3:
            add_line(s3, 0.85, oy + 1.06, 12.48, oy + 1.06, color=C_LINE, width_pt=0.5)

    # =========================================================================
    # SLIDE 4: DATASET (Text/specs on left + 1 clean 3x3 grid on right)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "System Design & Methodology", "Dataset & Preprocessing Pipeline", 4, TOTAL)

    add_points(s4, 0.85, 1.90, 6.2, 4.70, [
        ("Source dataset", "AFHQ-Cat (5,653 aligned RGB cat faces at 128×128 resolution)."),
        ("Normalization", "Pixels scaled to [-1, 1]; batch size of 32 gives 176 batches per epoch."),
        ("RAM tensor caching", "All 5,653 images are pre-decoded once into a 265 MB uint8 tensor in RAM, reducing batch fetch latency to <0.5 ms without multiprocessing overhead."),
        ("Leak-free augmentation", "Random horizontal flips (p = 0.5) and ±8 px reflection-padded translations. Color jitter and cutout are intentionally disabled so distortions never leak into generated cats."),
    ], size=13, space_after=15)

    add_picture_fit(s4, os.path.join(ASSETS_DIR, "dataset_samples.png"), 7.55, 1.82, 4.85, 4.85)
    add_text(s4, 7.55, 6.72, 4.85, 0.25, "Sample real images from AFHQ-Cat (128×128)",
             size=9.5, color=C_MUTED, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 5: SYSTEM DESIGN (Minimal monochrome architecture diagram)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "System Design & Methodology", "CatGAN v4 Architecture Overview", 5, TOTAL)

    add_text(s5, 0.85, 1.82, 11.0, 0.32, "Generator Pipeline  (7.95M Parameters, EMA Shadow Weights)",
             size=13, color=C_WHITE, bold=True)
    g_steps = [
        ("Latent z", "128-D Gaussian\n+ PixelNorm"),
        ("Mapping MLP", "6 EqualLinear layers\nlr_mul = 0.01 → w (256-D)"),
        ("4×4 Stem", "Learned 4×4×384\nconstant + ToRGB"),
        ("Synthesis Blocks", "8² → 16² → 32² → 64² → 128²\nModulated Conv + Noise"),
        ("Skip-RGB Output", "Multi-scale bilinear\nRGB sum → 3×128×128"),
    ]
    bw, bh = 2.12, 1.45
    gap = 0.26
    for idx, (t_str, b_str) in enumerate(g_steps):
        bx = 0.85 + idx * (bw + gap)
        by = 2.25
        if idx > 0:
            add_line(s5, bx - gap, by + bh / 2, bx, by + bh / 2, color=C_MUTED, width_pt=1.0)
        add_box(s5, bx, by, bw, bh)
        add_text(s5, bx + 0.12, by + 0.18, bw - 0.24, 0.32, t_str, size=11.5, color=C_WHITE, bold=True)
        add_text(s5, bx + 0.12, by + 0.56, bw - 0.24, 0.75, b_str, size=10, color=C_BODY)

    add_text(s5, 0.85, 4.18, 11.0, 0.32, "Discriminator & Adversarial Objective  (9.23M Parameters)",
             size=13, color=C_WHITE, bold=True)
    d_steps = [
        ("Input Pair", "Real 128×128 cat\nor generated cat"),
        ("Augmentation", "Horizontal flip +\n±8 px reflect shift"),
        ("Residual Blocks", "128² → 64² → 32² → 16² → 8² → 4²\nEqualConv2d + 1/√2 skip"),
        ("MinibatchStd", "Group=4 feature std\nprevents mode collapse"),
        ("Loss + Lazy R1", "Softplus logistic loss +\nR1 penalty every 16 steps"),
    ]
    for idx, (t_str, b_str) in enumerate(d_steps):
        bx = 0.85 + idx * (bw + gap)
        by = 4.62
        if idx > 0:
            add_line(s5, bx - gap, by + bh / 2, bx, by + bh / 2, color=C_MUTED, width_pt=1.0)
        add_box(s5, bx, by, bw, bh)
        add_text(s5, bx + 0.12, by + 0.18, bw - 0.24, 0.32, t_str, size=11.5, color=C_WHITE, bold=True)
        add_text(s5, bx + 0.12, by + 0.56, bw - 0.24, 0.75, b_str, size=10, color=C_BODY)

    # =========================================================================
    # SLIDE 6: METHODOLOGY + PARAMETER CHART (1 clean monochrome chart)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "System Design & Methodology", "Key StyleGAN2 Mechanisms & Parameter Scale", 6, TOTAL)

    add_points(s6, 0.85, 1.92, 5.5, 4.60, [
        ("Weight modulation & demodulation",
         "Replaces BatchNorm by scaling convolution weights per style w and normalizing output unit variance analytically."),
        ("Equalized learning rate",
         "Scales weights dynamically at runtime by 1/√(c_in·k²), keeping gradient updates balanced across all spatial resolutions."),
        ("Channel schedule (384 → 48)",
         "Concentrates parameters in coarse 4×4–16×16 blocks for strong anatomy while keeping 64×64–128×128 convolutions fast."),
        ("Lazy R1 regularization (γ = 2.0)",
         "Computes the gradient penalty on real images once every 16 steps, cutting regularization overhead by over 90%."),
    ], size=12.8, space_after=14)

    add_picture_fit(s6, os.path.join(ASSETS_DIR, "params_chart.png"), 6.65, 1.88, 5.85, 4.45)

    # =========================================================================
    # SLIDE 7: NOISE TO OUTPUT CAT (1 clean horizontal strip + brief notes)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Implementation & Results", "From Random Input Noise to 128×128 Output", 7, TOTAL)

    add_picture_fit(s7, os.path.join(ASSETS_DIR, "noise_to_cat.png"), 0.85, 1.95, 11.63, 2.85)

    add_line(s7, 0.85, 5.05, 12.48, 5.05, color=C_LINE, width_pt=0.75)
    add_points(s7, 0.85, 5.28, 11.6, 1.60, [
        ("Coarse scales (4×4 – 16×16)", "Establish head orientation, ear placement, and bilateral eye symmetry from the mapped style vector w."),
        ("Fine scales (64×64 – 128×128)", "Accumulate Skip-RGB residuals and per-pixel stochastic noise to render fur strands, whiskers, and eye reflections."),
    ], size=13, space_after=10)

    # =========================================================================
    # SLIDE 8: IMPLEMENTATION & LOSS GRAPH (Specs on left + 1 loss plot on right)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Implementation & Results", "Training Configuration & Loss Dynamics", 8, TOTAL)

    add_points(s8, 0.85, 1.95, 5.2, 4.60, [
        ("Hardware & precision", "Trained on an NVIDIA RTX 5060 Laptop GPU using bfloat16 mixed precision and TF32 matrix math."),
        ("Optimization", "Fused CUDA Adam (lr = 0.002, β₁ = 0.0, β₂ = 0.99) over 250 epochs (44,000 steps, ~2.8 hours total)."),
        ("Stable equilibrium", "After initial structure formation (epochs 1–15), Generator and Discriminator losses remain balanced near ~1.1 without mode collapse."),
        ("Cosine LR cooldown", "Over the final 25% of training (epochs 188–250), learning rate decays smoothly to 0.0005 to refine fine fur textures."),
    ], size=12.8, space_after=14)

    add_picture_fit(s8, os.path.join(ASSETS_DIR, "loss_curve_clean.png"), 6.35, 1.88, 6.15, 4.45)

    # =========================================================================
    # SLIDE 9: GENERATED RESULTS (Notes on left + 1 clean 4x4 grid on right)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Implementation & Results", "Synthesized 128×128 Cat Portraits (Model v4)", 9, TOTAL)

    add_points(s9, 0.85, 1.95, 5.6, 4.60, [
        ("Anatomical consistency", "Consistent eye alignment, natural ear geometry, and sharp whisker detail across diverse head poses."),
        ("Layer-selective truncation", "Inference applies ψ = 0.75 on coarse pose layers (0–5) for clean structure and ψ = 1.10 on fine color layers (6–10) for rich coat variety."),
        ("Coat & breed diversity", "Generates ginger tabbies, grey shorthairs, tuxedo cats, Siamese points, calicos, white, and black cats without warm-tone collapse."),
        ("Fast reproducible inference", "Generates a full 49-cat grid in ~2 seconds from locked EMA weights with zero retraining."),
    ], size=12.8, space_after=14)

    add_picture_fit(s9, os.path.join(ASSETS_DIR, "results_grid_4x4.png"), 7.15, 1.78, 5.05, 5.05)

    # =========================================================================
    # SLIDE 10: COMPARISON v3 vs v4 (Minimal table on left + 1 bar chart on right)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Implementation & Results", "Model Evolution: FastGAN (v3) vs. StyleGAN2 (v4)", 10, TOTAL)

    rows = [
        ("Aspect", "v3 (FastGAN)", "v4 (StyleGAN2)"),
        ("Latent input", "Direct noise z", "6-layer z → w MLP"),
        ("Normalization", "BatchNorm2d", "Weight demodulation"),
        ("Regularization", "SpectralNorm + Hinge", "Equalized LR + Lazy R1"),
        ("Parameters", "8.85M", "17.18M"),
        ("Pass rate (D ≥ -0.5)", "18%", "59% (3.3× higher)"),
    ]
    tx = [0.85, 2.85, 4.75]
    tw = [1.95, 1.85, 1.95]
    add_line(s10, 0.85, 1.95, 6.65, 1.95, color=C_BORDER, width_pt=1.0)
    for r_i, (c0, c1, c2) in enumerate(rows):
        ry = 2.05 + r_i * 0.66
        hdr = (r_i == 0)
        add_text(s10, tx[0], ry, tw[0], 0.50, c0, size=11, color=C_WHITE if hdr else C_MUTED, bold=True)
        add_text(s10, tx[1], ry, tw[1], 0.50, c1, size=11, color=C_WHITE if hdr else C_BODY, bold=hdr)
        add_text(s10, tx[2], ry, tw[2], 0.50, c2, size=11, color=C_WHITE, bold=True)
        add_line(s10, 0.85, ry + 0.55, 6.65, ry + 0.55, color=C_BORDER if hdr else C_LINE, width_pt=0.75 if hdr else 0.5)

    add_picture_fit(s10, os.path.join(ASSETS_DIR, "eval_comparison.png"), 6.95, 1.90, 5.55, 4.25)

    # =========================================================================
    # SLIDE 11: CONCLUSION & FUTURE WORK (Clean two-column text, zero images)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Conclusion & Future Work", "Summary & Next Steps", 11, TOTAL)

    add_text(s11, 0.85, 1.88, 5.4, 0.35, "Conclusion", size=15, color=C_WHITE, bold=True)
    add_points(s11, 0.85, 2.35, 5.4, 4.20, [
        "Transitioning from FastGAN (v3) to a BatchNorm-free StyleGAN2 architecture (v4) resolved structural warping and color-cast artifacts.",
        "Disentangled w-space style mixing and layer-selective truncation enabled sharp facial geometry alongside diverse coat colors.",
        "Leak-free reflection augmentation, Lazy R1, and bfloat16 Tensor Cores delivered stable 250-epoch convergence on 5,653 images in under 3 hours.",
    ], size=13, space_after=16)

    add_line(s11, 6.65, 1.88, 6.65, 6.30, color=C_LINE, width_pt=0.75)

    add_text(s11, 7.05, 1.88, 5.4, 0.35, "Future Work", size=15, color=C_WHITE, bold=True)
    add_points(s11, 7.05, 2.35, 5.4, 4.20, [
        ("Higher resolution (256×256 / 512×512)", "Extend the synthesis pyramid with Adaptive Discriminator Augmentation (ADA)."),
        ("Conditional attribute control", "Condition w-space on breed labels or text embeddings for targeted generation."),
        ("GAN inversion (W+ projection)", "Train an encoder to project real cat photographs into latent space for semantic editing."),
        ("Standardized FID tracking", "Log Fréchet Inception Distance across checkpoints alongside an interactive web demo."),
    ], size=13, space_after=14)

    prs.save(OUT_PPTX)
    print(f"Minimal black presentation saved -> {OUT_PPTX}")


if __name__ == "__main__":
    build_deck()
