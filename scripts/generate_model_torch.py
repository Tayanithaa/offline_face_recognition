"""
generate_model_torch.py
Builds MobileFaceNet in PyTorch, exports to ONNX, then converts to TFLite
via onnx2tf. Avoids TensorFlow's /proc sandbox issues during model building.

Pipeline:
    PyTorch (build + forward pass check)
    → ONNX export (torch.onnx)
    → TFLite (onnx2tf)

Output: models/mobilefacenet.tflite

Usage:
    python3 scripts/generate_model_torch.py
"""

import os
import sys
import shutil
import tempfile

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# MobileFaceNet in PyTorch
# NCHW layout: (batch, channels, height, width)
# ---------------------------------------------------------------------------

class ConvBnPReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                              padding=padding, groups=groups, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.PReLU(out_ch)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class LinearBottleneck(nn.Module):
    """Linear bottleneck with optional residual (MobileNetV2 block)."""

    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        hidden = int(in_ch * expand_ratio)
        self.use_res = (stride == 1 and in_ch == out_ch)

        self.expand  = ConvBnPReLU(in_ch, hidden, kernel=1, stride=1, padding=0)
        self.dw      = ConvBnPReLU(hidden, hidden, kernel=3, stride=stride,
                                   padding=1, groups=hidden)
        # Linear projection — no activation
        self.proj_conv = nn.Conv2d(hidden, out_ch, 1, bias=False)
        self.proj_bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        identity = x
        out = self.expand(x)
        out = self.dw(out)
        out = self.proj_bn(self.proj_conv(out))
        if self.use_res:
            out = out + identity
        return out


def _make_stage(in_ch, out_ch, stride, expand, repeat):
    blocks = [LinearBottleneck(in_ch, out_ch, stride, expand)]
    for _ in range(1, repeat):
        blocks.append(LinearBottleneck(out_ch, out_ch, 1, expand))
    return nn.Sequential(*blocks)


class MobileFaceNet(nn.Module):
    """
    MobileFaceNet — 112x112 input, 128-d L2-normalised embedding output.
    Architecture from: Chen et al., 2018 (arXiv:1804.07573)
    """

    def __init__(self, embedding_dim: int = 128):
        super().__init__()

        # Initial convolutions
        self.s1_conv = ConvBnPReLU(3,  64, kernel=3, stride=2, padding=1)   # 56x56
        self.s1_dw   = ConvBnPReLU(64, 64, kernel=3, stride=1, padding=1, groups=64)

        # Linear bottleneck stages
        self.s2  = _make_stage(64,  64,  stride=2, expand=2, repeat=5)   # 28x28
        self.s3a = _make_stage(64,  128, stride=2, expand=4, repeat=1)   # 14x14
        self.s3b = _make_stage(128, 128, stride=1, expand=2, repeat=6)
        self.s4a = _make_stage(128, 128, stride=2, expand=4, repeat=1)   # 7x7
        self.s4b = _make_stage(128, 128, stride=1, expand=2, repeat=2)

        # Pointwise expansion
        self.s5_conv = ConvBnPReLU(128, 512, kernel=1, stride=1, padding=0)

        # Global Depthwise Conv (7x7 spatial)
        self.gdconv    = nn.Conv2d(512, 512, kernel_size=7, groups=512, bias=False)
        self.gdconv_bn = nn.BatchNorm2d(512)

        # Projection to embedding dim (linear, no activation)
        self.proj_conv = nn.Conv2d(512, embedding_dim, 1, bias=False)
        self.proj_bn   = nn.BatchNorm2d(embedding_dim)

    def forward(self, x):
        # x: (B, 3, 112, 112)  values in [-1, 1]
        x = self.s1_conv(x)
        x = self.s1_dw(x)
        x = self.s2(x)
        x = self.s3a(x)
        x = self.s3b(x)
        x = self.s4a(x)
        x = self.s4b(x)
        x = self.s5_conv(x)
        x = self.gdconv_bn(self.gdconv(x))    # (B, 512, 1, 1)
        x = self.proj_bn(self.proj_conv(x))   # (B, 128, 1, 1)
        x = x.flatten(1)                       # (B, 128)
        x = F.normalize(x, p=2, dim=1)        # L2 normalise
        return x


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def build_and_verify() -> MobileFaceNet:
    print("[1/3] Building MobileFaceNet in PyTorch...")
    model = MobileFaceNet(embedding_dim=128)
    model.eval()

    total = sum(p.numel() for p in model.parameters())
    print(f"      Parameters : {total:,}")

    dummy = torch.randn(1, 3, 112, 112)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 128), f"Unexpected output shape: {out.shape}"
    norm = out.norm(dim=1).item()
    assert abs(norm - 1.0) < 0.01, f"L2 norm {norm:.4f} is not ~1.0"
    print(f"      Output shape: {tuple(out.shape)}")
    print(f"      L2 norm     : {norm:.6f}  ✓")
    return model


def export_onnx(model: MobileFaceNet, onnx_path: str) -> None:
    print(f"[2/3] Exporting to ONNX → {onnx_path}")
    dummy = torch.randn(1, 3, 112, 112)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        opset_version=12,
        input_names=["input_image"],
        output_names=["embedding"],
        dynamic_axes={"input_image": {0: "batch"}, "embedding": {0: "batch"}},
        do_constant_folding=True,
    )
    print(f"      Saved ONNX ({os.path.getsize(onnx_path) / 1024:.1f} KB)")


def convert_onnx_to_tflite(onnx_path: str, tflite_path: str) -> None:
    """Convert ONNX → TFLite using onnx2tf."""
    print(f"[3/3] Converting ONNX → TFLite → {tflite_path}")
    import onnx2tf

    out_dir = tempfile.mkdtemp(prefix="onnx2tf_")
    try:
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=out_dir,
            non_verbose=True,
        )
        # onnx2tf writes <model_name>_float32.tflite (or similar)
        tflite_files = [
            f for f in os.listdir(out_dir) if f.endswith(".tflite")
        ]
        if not tflite_files:
            # Fallback: look for SavedModel and convert manually
            _savedmodel_to_tflite(out_dir, tflite_path)
            return

        src = os.path.join(out_dir, sorted(tflite_files)[0])
        shutil.copy2(src, tflite_path)
        print(f"      Saved TFLite ({os.path.getsize(tflite_path) / 1024:.1f} KB)")
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def _savedmodel_to_tflite(saved_model_dir: str, tflite_path: str) -> None:
    """Fallback: convert SavedModel → TFLite using tf.lite.TFLiteConverter."""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    sm_dirs = [
        d for d in os.listdir(saved_model_dir)
        if os.path.isdir(os.path.join(saved_model_dir, d))
    ]
    sm_path = os.path.join(saved_model_dir, sm_dirs[0]) if sm_dirs else saved_model_dir

    converter = tf.lite.TFLiteConverter.from_saved_model(sm_path)
    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"      Saved TFLite via SavedModel ({len(tflite_model) / 1024:.1f} KB)")


def verify_tflite(tflite_path: str) -> None:
    """Quick inference test using tflite-runtime or tensorflow.lite."""
    try:
        import tflite_runtime.interpreter as tflite
        Interpreter = tflite.Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

    interp = Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    # TFLite expects NHWC: (1, 112, 112, 3)
    dummy = np.random.uniform(-1, 1, inp["shape"]).astype(np.float32)
    interp.set_tensor(inp["index"], dummy)
    interp.invoke()
    result = interp.get_tensor(out["index"])

    norm = float(np.linalg.norm(result[0]))
    print(f"\n  TFLite verification:")
    print(f"    Input  shape : {inp['shape']}")
    print(f"    Output shape : {out['shape']}")
    print(f"    Output norm  : {norm:.6f}  {'✓' if abs(norm - 1.0) < 0.05 else '✗ (unexpected)'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    models_dir  = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)

    tflite_path = os.path.join(models_dir, "mobilefacenet.tflite")
    onnx_path   = os.path.join(models_dir, "mobilefacenet.onnx")

    print("\n=== MobileFaceNet TFLite Generator ===\n")

    model = build_and_verify()
    export_onnx(model, onnx_path)
    convert_onnx_to_tflite(onnx_path, tflite_path)
    verify_tflite(tflite_path)

    print(f"\nModel saved to: {os.path.abspath(tflite_path)}")
    print("Replace the random weights with a trained checkpoint for production use.")
    print("See README.md § TFLite Conversion Guide for instructions.\n")


if __name__ == "__main__":
    main()
