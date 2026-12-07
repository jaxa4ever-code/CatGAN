"""Export CatGAN v4 (StyleGAN2 128x128) EMA Generator to a single self-contained ONNX model."""

import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
HF_SPACE_DIR = os.path.abspath(os.path.join(HERE, "..", "hf_space"))
if HF_SPACE_DIR not in sys.path:
    sys.path.insert(0, HF_SPACE_DIR)

from model import Z_DIM, load_generator  # noqa: E402

WEIGHTS_PATH = os.path.abspath(
    os.path.join(HERE, "..", "..", "saved_models", "v4_stylegan2_128x128", "checkpoints", "generator_ema.pth")
)
ONNX_OUT_PATH = os.path.join(HERE, "catgan_v4.onnx")


class OnnxCatGANGenerator(nn.Module):
    """ONNX-friendly wrapper exposing z_pose, z_color, psi_pose, psi_color, and cutoff."""

    def __init__(self, gen: nn.Module):
        super().__init__()
        self.gen = gen
        self.register_buffer("layer_idx", torch.arange(gen.num_ws, dtype=torch.int64).view(1, gen.num_ws, 1))

    def forward(
        self,
        z_pose: torch.Tensor,
        z_color: torch.Tensor,
        psi_pose: torch.Tensor,
        psi_color: torch.Tensor,
        cutoff: torch.Tensor,
    ) -> torch.Tensor:
        w_p_raw = self.gen.mapping(z_pose)
        w_c_raw = self.gen.mapping(z_color)
        w_avg = self.gen.w_avg.to(w_p_raw.dtype)

        w_pose = w_avg + psi_pose * (w_p_raw - w_avg)
        w_col = w_avg + psi_color * (w_c_raw - w_avg)

        pose_mask = (self.layer_idx < cutoff).to(w_pose.dtype)
        ws = pose_mask * w_pose.unsqueeze(1) + (1.0 - pose_mask) * w_col.unsqueeze(1)

        x = self.gen.const.to(ws.dtype).expand(z_pose.size(0), -1, -1, -1)
        x = self.gen.conv4(x, ws[:, 0], noise_scale=0.0)
        rgb = self.gen.rgb4(x, ws[:, 0])
        i = 1
        for blk in self.gen.blocks:
            x, rgb = blk(x, ws[:, i], ws[:, i + 1], rgb, noise_scale=0.0)
            i += 2
        return rgb.clamp(-1.0, 1.0)


def _fold_modulated_convs(gen: nn.Module) -> None:
    """Precompute scaled weights and demodulation w_sq so ONNX does not duplicate conv weights."""
    from model import EqualLinear, ModulatedConv2d
    import torch.nn.functional as F

    for m in gen.modules():
        if isinstance(m, EqualLinear):
            with torch.no_grad():
                m.weight.mul_(m.scale)
                m.bias.mul_(m.lr_mul)
                m.scale = 1.0
                m.lr_mul = 1.0
        elif isinstance(m, ModulatedConv2d):
            with torch.no_grad():
                w_scaled = m.weight.float() * m.scale
                m.weight.copy_(w_scaled)
                m.scale = 1.0
                if m.demodulate:
                    w_sq = w_scaled.square().sum(dim=(2, 3))
                    m.register_buffer("w_sq_precomputed", w_sq)

                    def _fast_forward(x, w, mod=m):
                        if mod.upsample:
                            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
                        s = mod.style(w)
                        y = F.conv2d(x * s.view(s.size(0), -1, 1, 1), mod.weight, padding=mod.k // 2)
                        d = torch.rsqrt(F.linear(s.square(), mod.w_sq_precomputed) + 1e-8)
                        return y * d.view(d.size(0), -1, 1, 1)

                    m.forward = _fast_forward


def main() -> None:
    device = torch.device("cpu")
    base_gen = load_generator(WEIGHTS_PATH, device)
    ref_wrapper = OnnxCatGANGenerator(load_generator(WEIGHTS_PATH, device)).eval()
    _fold_modulated_convs(base_gen)
    wrapper = OnnxCatGANGenerator(base_gen).eval()

    z_pose = torch.randn(2, Z_DIM, dtype=torch.float32)
    z_color = torch.randn(2, Z_DIM, dtype=torch.float32)
    psi_pose = torch.tensor([0.75], dtype=torch.float32)
    psi_color = torch.tensor([1.10], dtype=torch.float32)
    cutoff = torch.tensor([6], dtype=torch.int64)

    print("Exporting ONNX model...")
    torch.onnx.export(
        wrapper,
        (z_pose, z_color, psi_pose, psi_color, cutoff),
        ONNX_OUT_PATH,
        input_names=["z_pose", "z_color", "psi_pose", "psi_color", "cutoff"],
        output_names=["rgb"],
        dynamic_axes={
            "z_pose": {0: "batch"},
            "z_color": {0: "batch"},
            "rgb": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Ensure single-file self-contained ONNX (no external .data sidecar)
    model_proto = onnx.load(ONNX_OUT_PATH, load_external_data=True)
    onnx.checker.check_model(model_proto)
    onnx.save_model(model_proto, ONNX_OUT_PATH, save_as_external_data=False)

    size_mb = os.path.getsize(ONNX_OUT_PATH) / (1024 * 1024)
    print(f"Saved {ONNX_OUT_PATH} ({size_mb:.2f} MB)")

    # Verify numerical parity against PyTorch for B=1 and B=4
    sess = ort.InferenceSession(ONNX_OUT_PATH, providers=["CPUExecutionProvider"])
    for batch, cut in [(1, 6), (4, 4)]:
        torch.manual_seed(123 + batch)
        zp = torch.randn(batch, Z_DIM, dtype=torch.float32)
        zc = torch.randn(batch, Z_DIM, dtype=torch.float32)
        pp = torch.tensor([0.75], dtype=torch.float32)
        pc = torch.tensor([1.10], dtype=torch.float32)
        ct = torch.tensor([cut], dtype=torch.int64)

        with torch.no_grad():
            pt_out = ref_wrapper(zp, zc, pp, pc, ct).numpy()

        t0 = time.perf_counter()
        ort_out = sess.run(
            None,
            {
                "z_pose": zp.numpy(),
                "z_color": zc.numpy(),
                "psi_pose": pp.numpy(),
                "psi_color": pc.numpy(),
                "cutoff": ct.numpy(),
            },
        )[0]
        ms = (time.perf_counter() - t0) * 1000.0
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"Parity check B={batch}, cutoff={cut}: max_abs_diff={max_diff:.2e} | ORT CPU: {ms:.0f} ms")
        assert max_diff < 1e-4, f"Mismatch too large: {max_diff}"

    print("ONNX export and parity verification PASSED!")


if __name__ == "__main__":
    main()
