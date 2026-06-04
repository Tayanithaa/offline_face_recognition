"""
MobileFaceNet Model Loader
Supports three backends (in priority order):
  1. TensorFlow Lite flat-buffer  (.tflite) — preferred for mobile parity
  2. TensorFlow SavedModel / Keras .h5      — full TF runtime
  3. ONNX Runtime                (.onnx)    — lightweight, cross-platform

Place the model file in the `models/` directory before running.
Download links and conversion instructions are in README.md.
"""

import logging
import os
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


def load_mobilefacenet(models_dir: str = "models") -> Callable[[np.ndarray], np.ndarray]:
    """
    Auto-detect and load a MobileFaceNet model from `models_dir`.

    Priority:
        1. *.tflite
        2. mobilefacenet.h5 / mobilefacenet_saved_model/
        3. *.onnx

    Returns:
        A callable  model_fn(input_batch) -> np.ndarray
        where input_batch has shape (1, 112, 112, 3) float32 in [-1, 1]
        and the output has shape (1, 128) float32.

    Raises:
        FileNotFoundError: if no supported model file is found.
        ImportError:       if the required backend library is not installed.
    """
    os.makedirs(models_dir, exist_ok=True)

    _REAL_MODEL_MIN_BYTES = 1 * 1024 * 1024   # real MobileFaceNet ≥ 1 MB

    # --- 1. TFLite ---
    tflite_path = _find_file(models_dir, ".tflite")
    if tflite_path:
        size = os.path.getsize(tflite_path)
        if size < _REAL_MODEL_MIN_BYTES:
            logger.warning(
                "%s is only %d KB — this looks like a placeholder with random weights.\n"
                "  Run  python scripts/download_models.py  to get the pretrained model.\n"
                "  Continuing anyway (shapes are correct; accuracy will be poor).",
                tflite_path, size // 1024,
            )
        return _load_tflite(tflite_path)

    # --- 2. ONNX (preferred for local use — download via scripts/download_models.py) ---
    onnx_path = _find_file(models_dir, ".onnx")
    if onnx_path:
        return _load_onnx(onnx_path)

    # --- 3. TensorFlow (SavedModel or .h5) ---
    h5_path = _find_file(models_dir, ".h5")
    saved_model_dir = os.path.join(models_dir, "mobilefacenet_saved_model")
    tf_path = h5_path or (saved_model_dir if os.path.isdir(saved_model_dir) else None)
    if tf_path:
        return _load_tensorflow(tf_path)

    raise FileNotFoundError(
        f"No MobileFaceNet model found in '{models_dir}'.\n"
        "Run the download script to get the pretrained model:\n"
        "  python scripts/download_models.py\n"
        "Or manually place one of the following in the models/ directory:\n"
        "  • mobilefacenet.onnx   (recommended — download with script above)\n"
        "  • mobilefacenet.tflite\n"
        "  • mobilefacenet.h5\n"
        "See README.md for details."
    )


# ---------------------------------------------------------------------------
# Backend loaders
# ---------------------------------------------------------------------------

def _load_tflite(path: str) -> Callable[[np.ndarray], np.ndarray]:
    """
    Load a TFLite flat-buffer and return an inference callable.

    Backend priority (highest compatibility first):
      1. ai_edge_litert  — modern replacement, ships with TF 2.16+
      2. tensorflow.lite — always matches the converter version used to build the model
      3. tflite_runtime  — lightweight but capped at schema 2.14; may fail on newer models
    """
    Interpreter = None

    # 1. ai_edge_litert (newest, recommended by Google for TF >= 2.16)
    try:
        from ai_edge_litert.interpreter import Interpreter  # noqa: F811
        logger.info("Using ai_edge_litert backend for %s", path)
    except ImportError:
        pass

    # 2. tensorflow.lite — best compatibility with TF-generated models
    if Interpreter is None:
        try:
            import os, warnings
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
            os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import tensorflow as tf
            Interpreter = tf.lite.Interpreter
            logger.info("Using tensorflow.lite backend for %s", path)
        except ImportError:
            pass

    # 3. tflite_runtime — lightweight fallback (schema <= 2.14 only)
    if Interpreter is None:
        try:
            import tflite_runtime.interpreter as _tflite
            Interpreter = _tflite.Interpreter
            logger.info("Using tflite_runtime backend for %s", path)
        except ImportError:
            pass

    if Interpreter is None:
        raise ImportError(
            "No TFLite interpreter found.\n"
            "Install one of: tensorflow, ai-edge-litert, or tflite-runtime"
        )

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        interpreter = Interpreter(model_path=path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    def infer(batch: np.ndarray) -> np.ndarray:
        interpreter.set_tensor(input_details[0]["index"], batch.astype(np.float32))
        interpreter.invoke()
        return interpreter.get_tensor(output_details[0]["index"])

    return infer


def _load_tensorflow(path: str) -> Callable[[np.ndarray], np.ndarray]:
    """Load a TF SavedModel or Keras .h5 and return an inference callable."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("Install tensorflow to use SavedModel / .h5 models.") from exc

    if path.endswith(".h5"):
        model = tf.keras.models.load_model(path, compile=False)
        logger.info("Loaded Keras .h5 model from %s", path)
    else:
        model = tf.saved_model.load(path)
        logger.info("Loaded TF SavedModel from %s", path)

    def infer(batch: np.ndarray) -> np.ndarray:
        return model(batch).numpy()

    return infer


def _load_onnx(path: str) -> Callable[[np.ndarray], np.ndarray]:
    """
    Load an ONNX model via onnxruntime and return an inference callable.

    Handles both input layouts automatically:
      • NHWC  (1, 112, 112, 3) — our home-generated models
      • NCHW  (1,   3, 112, 112) — InsightFace / most pretrained models
    The caller always passes NHWC; this function transposes when needed.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("Install onnxruntime to use .onnx models.") from exc

    providers = ["CPUExecutionProvider"]
    session     = ort.InferenceSession(path, providers=providers)
    input_info  = session.get_inputs()[0]
    input_name  = input_info.name
    output_name = session.get_outputs()[0].name

    # Detect input layout: NCHW when axis-1 is the channel dim (== 3 for RGB)
    shape = input_info.shape   # e.g. [1, 3, 112, 112] or [1, 112, 112, 3]
    is_nchw = (
        len(shape) == 4
        and isinstance(shape[1], int)
        and shape[1] == 3
        and isinstance(shape[2], int)
        and shape[2] != 3
    )
    logger.info(
        "Loaded ONNX model from %s  [input shape=%s, layout=%s]",
        path, list(shape), "NCHW" if is_nchw else "NHWC",
    )

    def infer(batch: np.ndarray) -> np.ndarray:
        """batch is always (N, H, W, C) NHWC from the caller."""
        inp = batch.astype(np.float32)
        if is_nchw:
            inp = inp.transpose(0, 3, 1, 2)   # NHWC → NCHW
        return session.run([output_name], {input_name: inp})[0]

    return infer


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _find_file(directory: str, extension: str) -> str | None:
    """Return the first file in `directory` with the given extension, or None."""
    for fname in os.listdir(directory):
        if fname.lower().endswith(extension):
            return os.path.join(directory, fname)
    return None
