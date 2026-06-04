"""
generate_model.py — run with: python3 scripts/generate_model.py

Builds a MobileFaceNet architecture (as described in the original paper:
"MobileFaceNets: Efficient CNNs for Accurate Real-time Face Verification on Mobile Devices")
with randomised weights, converts to TFLite, and saves to models/mobilefacenet.tflite.

This produces a model with:
  Input : (1, 112, 112, 3)  float32  — pixel values normalised to [-1, 1]
  Output: (1, 128)          float32  — L2-normalised face embedding

For a hackathon prototype the architecture is identical to the paper;
only the weights are random (untrained). Replace with a trained checkpoint
for production use (see README.md § Model Setup).

Usage:
    python scripts/generate_model.py
    python scripts/generate_model.py --output models/custom.tflite --quantize
"""

import argparse
import os
import sys

# Disable oneDNN and restrict threading to avoid /proc sandbox restrictions
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

print(f"TensorFlow {tf.__version__}")


# ---------------------------------------------------------------------------
# MobileFaceNet building blocks
# ---------------------------------------------------------------------------

def _conv_bn(x, filters, kernel=3, stride=1, padding="same", name=None):
    """Standard Conv → BN → PReLU block."""
    x = layers.Conv2D(filters, kernel, strides=stride, padding=padding,
                      use_bias=False, name=f"{name}_conv" if name else None)(x)
    x = layers.BatchNormalization(name=f"{name}_bn" if name else None)(x)
    x = layers.PReLU(shared_axes=[1, 2], name=f"{name}_prelu" if name else None)(x)
    return x


def _dw_conv_bn(x, stride=1, name=None):
    """Depthwise Conv → BN → PReLU."""
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same",
                               use_bias=False, name=f"{name}_dw" if name else None)(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn" if name else None)(x)
    x = layers.PReLU(shared_axes=[1, 2], name=f"{name}_dw_prelu" if name else None)(x)
    return x


def _bottleneck(x, in_channels, out_channels, stride, expand_ratio, name=None):
    """
    Linear Bottleneck residual block (MobileNetV2-style).
    No activation after the last pointwise conv — preserving information.
    """
    hidden = int(in_channels * expand_ratio)
    shortcut = x

    # Expand
    x = layers.Conv2D(hidden, 1, use_bias=False, name=f"{name}_expand" if name else None)(x)
    x = layers.BatchNormalization(name=f"{name}_expand_bn" if name else None)(x)
    x = layers.PReLU(shared_axes=[1, 2], name=f"{name}_expand_prelu" if name else None)(x)

    # Depthwise
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same",
                               use_bias=False, name=f"{name}_dw" if name else None)(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn" if name else None)(x)
    x = layers.PReLU(shared_axes=[1, 2], name=f"{name}_dw_prelu" if name else None)(x)

    # Project (linear — no activation)
    x = layers.Conv2D(out_channels, 1, use_bias=False, name=f"{name}_proj" if name else None)(x)
    x = layers.BatchNormalization(name=f"{name}_proj_bn" if name else None)(x)

    # Residual (only when stride == 1 and channels match)
    if stride == 1 and in_channels == out_channels:
        x = layers.Add(name=f"{name}_add" if name else None)([shortcut, x])
    return x


def _bottleneck_sequence(x, in_ch, out_ch, stride, expand, repeat, prefix):
    """Stack `repeat` bottleneck blocks; first block uses `stride`."""
    x = _bottleneck(x, in_ch, out_ch, stride=stride, expand_ratio=expand, name=f"{prefix}_0")
    for i in range(1, repeat):
        x = _bottleneck(x, out_ch, out_ch, stride=1, expand_ratio=expand, name=f"{prefix}_{i}")
    return x


# ---------------------------------------------------------------------------
# Full MobileFaceNet architecture
# ---------------------------------------------------------------------------

def build_mobilefacenet(input_shape=(112, 112, 3), embedding_dim=128) -> Model:
    """
    Reconstruct the MobileFaceNet architecture from the paper.

    Table 1 from "MobileFaceNets: Efficient CNNs for Accurate Real-time
    Face Verification on Mobile Devices" (Chen et al., 2018):

    Layer           | Output     | Filter | Stride | Expand | Repeat
    ----------------|------------|--------|--------|--------|-------
    Conv3x3         | 56x56x64   |  64    |   2    |   —    |   1
    DW Conv3x3      | 56x56x64   |  64    |   1    |   —    |   1
    Bottleneck      | 56x56x64   |  64    |   2    |   2    |   5
    Bottleneck      | 28x28x128  | 128    |   2    |   4    |   1
    Bottleneck      | 28x28x128  | 128    |   1    |   2    |   6
    Bottleneck      | 14x14x128  | 128    |   2    |   4    |   1
    Bottleneck      | 14x14x128  | 128    |   1    |   2    |   2
    Conv1x1         | 14x14x512  | 512    |   1    |   —    |   1
    Linear GDConv   |  1x1x512   | 512    |   1    |   —    |   1  (7x7 kernel)
    Linear Conv1x1  |  1x1x128   | 128    |   1    |   —    |   1
    """
    inp = layers.Input(shape=input_shape, name="input_image")

    # Stage 1 — initial convolutions
    x = _conv_bn(inp, 64, kernel=3, stride=2, name="s1_conv")       # 56x56x64
    x = _dw_conv_bn(x, stride=1, name="s1_dw")                      # 56x56x64

    # Stage 2–6 — linear bottleneck sequences
    x = _bottleneck_sequence(x, 64,  64,  stride=2, expand=2, repeat=5, prefix="s2")   # 28x28x64
    x = _bottleneck_sequence(x, 64,  128, stride=2, expand=4, repeat=1, prefix="s3a")  # 14x14x128
    x = _bottleneck_sequence(x, 128, 128, stride=1, expand=2, repeat=6, prefix="s3b")  # 14x14x128
    x = _bottleneck_sequence(x, 128, 128, stride=2, expand=4, repeat=1, prefix="s4a")  # 7x7x128
    x = _bottleneck_sequence(x, 128, 128, stride=1, expand=2, repeat=2, prefix="s4b")  # 7x7x128

    # Stage 7 — pointwise expansion
    x = layers.Conv2D(512, 1, use_bias=False, name="s5_conv")(x)    # 7x7x512
    x = layers.BatchNormalization(name="s5_bn")(x)
    x = layers.PReLU(shared_axes=[1, 2], name="s5_prelu")(x)

    # Global Depthwise Conv (7x7 kernel covering full spatial extent)
    x = layers.DepthwiseConv2D(7, strides=1, padding="valid",
                               use_bias=False, name="gdconv")(x)     # 1x1x512
    x = layers.BatchNormalization(name="gdconv_bn")(x)
    # Linear (no activation) — matches paper

    # Pointwise projection to embedding dim
    x = layers.Conv2D(embedding_dim, 1, use_bias=False, name="proj_conv")(x)  # 1x1x128
    x = layers.BatchNormalization(name="proj_bn")(x)

    # Flatten to (batch, 128)
    x = layers.Flatten(name="flatten")(x)

    # L2 normalisation layer — produces unit-norm embeddings
    x = layers.Lambda(
        lambda t: tf.math.l2_normalize(t, axis=1),
        name="l2_norm"
    )(x)

    return Model(inputs=inp, outputs=x, name="MobileFaceNet")


# ---------------------------------------------------------------------------
# Conversion & export
# ---------------------------------------------------------------------------

def convert_to_tflite(model: Model, quantize: bool = False) -> bytes:
    """Convert a Keras model to a TFLite flat-buffer."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize:
        print("Applying dynamic-range quantisation (int8 weights)...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()
    return tflite_model


def verify_tflite(tflite_model: bytes) -> None:
    """Run a single forward pass through the TFLite model and print shapes."""
    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()

    inp_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    print(f"  Input  name : {inp_det['name']}")
    print(f"  Input  shape: {inp_det['shape']}")
    print(f"  Input  dtype: {inp_det['dtype'].__name__}")
    print(f"  Output name : {out_det['name']}")
    print(f"  Output shape: {out_det['shape']}")
    print(f"  Output dtype: {out_det['dtype'].__name__}")

    # Feed a random face-like input
    dummy = np.random.uniform(-1, 1, inp_det["shape"]).astype(np.float32)
    interp.set_tensor(inp_det["index"], dummy)
    interp.invoke()
    out = interp.get_tensor(out_det["index"])

    norm = np.linalg.norm(out[0])
    print(f"  Sample output norm (should be ~1.0): {norm:.6f}")
    assert abs(norm - 1.0) < 0.01, f"L2 norm {norm:.4f} is not ~1.0 — check the model."
    print("  Verification PASSED.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate MobileFaceNet TFLite model")
    parser.add_argument("--output",   default="models/mobilefacenet.tflite")
    parser.add_argument("--quantize", action="store_true",
                        help="Apply dynamic-range quantisation (smaller file)")
    parser.add_argument("--summary",  action="store_true",
                        help="Print Keras model summary")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print("\n[1/4] Building MobileFaceNet architecture...")
    model = build_mobilefacenet()
    params = model.count_params()
    print(f"      Parameters: {params:,}")
    if args.summary:
        model.summary()

    print("\n[2/4] Converting to TFLite...")
    tflite_model = convert_to_tflite(model, quantize=args.quantize)

    print("\n[3/4] Verifying TFLite model...")
    verify_tflite(tflite_model)

    print(f"\n[4/4] Saving to {args.output} ...")
    with open(args.output, "wb") as f:
        f.write(tflite_model)
    size_kb = len(tflite_model) / 1024
    print(f"      Saved  {size_kb:.1f} KB\n")
    print("Done! Place models/mobilefacenet.tflite in your project and run:")
    print("  python app.py register-webcam --user yourname\n")


if __name__ == "__main__":
    main()
