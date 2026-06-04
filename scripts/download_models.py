"""
scripts/download_models.py
──────────────────────────
Downloads a real pretrained MobileFaceNet face recognition model from the
InsightFace model zoo (buffalo_sc pack, Apache-2.0 licence).

Model: w600k_mbf  (MobileFaceNet trained on WebFace600K)
  • Input  : (1, 3, 112, 112) float32  — NCHW, pixel range [-1, 1]
  • Output : (1, 512) float32  — L2-normalised 512-d face embedding
  • Size   : ~16 MB ONNX

Usage:
    python scripts/download_models.py

Downloads to:
    models/mobilefacenet.onnx          ← face recognition model
    models/face_landmarker.task        ← MediaPipe liveness model (if missing)
"""

import hashlib
import io
import os
import sys
import urllib.request
import zipfile

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

BUFFALO_SC_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
)

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded * 100 / total_size, 100)
        bar = "#" * int(pct // 2)
        sys.stdout.write(f"\r  [{bar:<50}] {pct:.1f}%")
        sys.stdout.flush()
        if downloaded >= total_size:
            print()
    else:
        mb = downloaded / (1024 * 1024)
        sys.stdout.write(f"\r  {mb:.1f} MB downloaded…")
        sys.stdout.flush()


def _download(url: str, dest: str, label: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {label}")
    print(f"  {url}")
    urllib.request.urlretrieve(url, dest, reporthook=_progress_hook)
    size_mb = os.path.getsize(dest) / (1024 * 1024)
    print(f"  Saved to {dest}  ({size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Specific download routines
# ---------------------------------------------------------------------------

def download_mobilefacenet(dest_path: str) -> None:
    """
    Download the buffalo_sc pack and extract w600k_mbf.onnx → dest_path.
    """
    if os.path.exists(dest_path):
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"  models/mobilefacenet.onnx already exists ({size_mb:.1f} MB) — skipping.")
        return

    # Download zip to a temp file
    zip_path = dest_path + ".buffalo_sc.zip"
    _download(BUFFALO_SC_URL, zip_path, "InsightFace buffalo_sc pack (MobileFaceNet ONNX)")

    # Extract the recognition model
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        rec_file = next((m for m in members if "w600k_mbf.onnx" in m), None)
        if rec_file is None:
            print(f"  ERROR: w600k_mbf.onnx not found in zip. Members: {members}")
            sys.exit(1)
        data = zf.read(rec_file)

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(data)

    size_mb = len(data) / (1024 * 1024)
    print(f"  Extracted w600k_mbf.onnx → {dest_path}  ({size_mb:.1f} MB)")

    os.remove(zip_path)
    print("  Cleaned up temporary zip file.")


def download_face_landmarker(dest_path: str) -> None:
    """Download the MediaPipe face_landmarker.task model."""
    if os.path.exists(dest_path):
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"  models/face_landmarker.task already exists ({size_mb:.1f} MB) — skipping.")
        return
    _download(FACE_LANDMARKER_URL, dest_path, "MediaPipe face_landmarker.task")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 60)
    print(" Model Download Script")
    print(" Secure Offline Facial Recognition & Liveness Detection")
    print("=" * 60)
    print()

    mobilefacenet_path  = os.path.join(MODELS_DIR, "mobilefacenet.onnx")
    face_landmarker_path = os.path.join(MODELS_DIR, "face_landmarker.task")

    print("[1/2] MobileFaceNet face recognition model")
    download_mobilefacenet(mobilefacenet_path)
    print()

    print("[2/2] MediaPipe Face Landmarker (liveness detection)")
    download_face_landmarker(face_landmarker_path)
    print()

    print("=" * 60)
    print(" All models ready.")
    print()
    print(" Model specs:")
    print("   mobilefacenet.onnx")
    print("     Input : (1, 3, 112, 112) float32  [NCHW, pixels in -1..1]")
    print("     Output: (1, 512) float32           [L2-normalised embedding]")
    print()
    print("   face_landmarker.task")
    print("     MediaPipe Tasks API face mesh for liveness blink/head-turn")
    print()
    print(" Next steps:")
    print("   cd project")
    print("   python app.py register-webcam --user yourname")
    print("   python app.py verify          --user yourname")
    print("=" * 60)


if __name__ == "__main__":
    main()
