# Secure Offline Facial Recognition & Liveness Detection System

A fully offline Python system for face registration, face verification, and liveness detection — designed for remote / no-internet locations. Built for integration into React Native via TFLite.

---

## Table of Contents
1. [Local Setup (with Webcam)](#local-setup-with-webcam)
2. [Project Structure](#project-structure)
3. [All Commands](#all-commands)
4. [How It Works](#how-it-works)
5. [TFLite Export for Mobile](#tflite-export-for-mobile)
6. [React Native Integration](#react-native-integration)
7. [Architecture](#architecture)

---

## Local Setup (with Webcam)

### Prerequisites
- Python 3.9 or later → https://python.org
- A webcam (built-in or USB)
- Git (to clone the repo)

### One-command setup

```bash
# Clone the repo
git clone <your-repo-url>
cd <repo-folder>

# Run the setup script — creates venv, installs deps, downloads pretrained model
chmod +x setup.sh
./setup.sh
```

> **Windows users:** run the steps in `setup.sh` manually in PowerShell.

### What the setup script does

| Step | What happens |
|------|-------------|
| 1 | Checks Python ≥ 3.9 |
| 2 | Creates `.venv/` virtual environment |
| 3 | Installs `requirements.txt` (OpenCV, MediaPipe, onnxruntime, …) |
| 4 | Downloads pretrained **MobileFaceNet ONNX** (~16 MB) from InsightFace |
| 4 | Downloads **MediaPipe face_landmarker.task** (~3.6 MB) for liveness |

### First run

```bash
# Activate the virtual environment
source .venv/bin/activate        # Windows: .venv\Scripts\activate

cd project

# Register your face — a window opens, press SPACE to capture, N when done
python app.py register-webcam --user yourname

# Verify identity — liveness challenge first, then face match
python app.py verify --user yourname
```

### Download models manually (if setup.sh fails)

```bash
source .venv/bin/activate
cd project
python scripts/download_models.py
```

---

## Project Structure

```
project/
├── models/                    ← Model files (gitignored — download via script)
│   ├── mobilefacenet.onnx     ← Pretrained InsightFace MobileFaceNet (w600k_mbf)
│   └── face_landmarker.task   ← MediaPipe face mesh for liveness detection
│
├── embeddings/                ← Auto-created: stored user face embeddings (.npz)
│
├── face_recognition/
│   ├── model_loader.py        ← Auto-detects TFLite / ONNX / TF backend
│   ├── registration.py        ← Face detection (Haar), crop, embed, store
│   ├── verification.py        ← Cosine similarity: 1-to-1 verify & 1-to-N identify
│   └── embeddings.py          ← Persistent .npz embedding store
│
├── liveness_detection/
│   ├── detector.py            ← MediaPipe Tasks API: EAR blink + yaw head-turn
│   └── challenge.py           ← Randomised challenge-response state machine
│
├── scripts/
│   ├── download_models.py     ← Downloads pretrained models (run this first!)
│   └── generate_model_torch.py← Generates placeholder model (dev/testing only)
│
├── tests/
│   └── test_system.py         ← 13 unit tests (no webcam required)
│
├── app.py                     ← CLI entry point
├── requirements.txt
└── README.md
```

---

## All Commands

### Camera-free (work anywhere, including Replit)

```bash
# Download pretrained models
python scripts/download_models.py

# Register from photo files
python app.py register --user alice --images face1.jpg face2.jpg face3.jpg
python app.py register --user alice --images photos/*.jpg --overwrite

# Verify from a photo file (no liveness)
python app.py verify-image --user alice --image query.jpg
python app.py verify-image --user alice --image query.jpg --threshold 0.70

# End-to-end pipeline demo with synthetic images (no photos needed)
python app.py demo

# List all registered users
python app.py list-users

# Run unit tests
python -m pytest tests/ -v
```

### Webcam (requires physical camera)

```bash
# Register via webcam — press SPACE to capture, N when done, Q to cancel
python app.py register-webcam --user alice

# Verify identity — liveness challenge + face match
python app.py verify --user alice
python app.py verify --user alice --threshold 0.65   # stricter matching
python app.py verify --user alice --skip-liveness    # skip liveness

# 1-to-N identification — who is this person?
python app.py identify
python app.py identify --threshold 0.60

# Standalone liveness test — 3 randomised challenges
python app.py liveness

# Use a different camera (default index = 0)
python app.py --camera 1 register-webcam --user alice
```

### Liveness challenge types
The system randomly selects 3 from: **Blink**, **Turn Left**, **Turn Right**.  
Each challenge has a 6-second window.

---

## How It Works

### Face Registration
1. **Detect** face in frame using OpenCV Haar cascade
2. **Crop + resize** to 112×112 px with 20% margin padding
3. **Embed** via MobileFaceNet → 512-d float32 vector
4. **L2-normalise** so cosine similarity = dot product
5. **Store** as `.npz` in `embeddings/<user_id>.npz`

Multiple captures per user are stored (not averaged) to handle lighting/angle variation.

### Face Verification
1. Extract embedding from query frame
2. Load all stored embeddings for the claimed user
3. Compute cosine similarity: `score = max(query · stored_embeddings)`
4. Accept if `score ≥ threshold` (default 0.60)

### Liveness Detection
- **EAR (Eye Aspect Ratio)** — 6 eye landmarks; blink detected when EAR drops below 0.22
- **Yaw estimation** — nose-tip vs ear distances give horizontal head orientation
- **Challenge-response** — user must complete randomly ordered BLINK / TURN_LEFT / TURN_RIGHT

### Pretrained Model
| Property | Value |
|---|---|
| Model | InsightFace `w600k_mbf` (MobileFaceNet) |
| Trained on | WebFace600K (600K identities) |
| Input | `(1, 3, 112, 112)` NCHW float32, pixels in `[-1, 1]` |
| Output | `(1, 512)` float32, L2-normalised |
| Licence | Apache 2.0 |
| Size | ~16 MB ONNX |

---

## TFLite Export for Mobile

If you need a `.tflite` file for Android / iOS deployment:

```python
# Convert the ONNX model to TFLite via tf2onnx + TensorFlow
# pip install tf2onnx tensorflow

import subprocess, tensorflow as tf

# Step 1: ONNX → TF SavedModel
subprocess.run([
    "python", "-m", "tf2onnx.convert",
    "--onnx", "models/mobilefacenet.onnx",
    "--output", "models/mobilefacenet_saved_model",
    "--opset", "13",
], check=True)

# Step 2: SavedModel → TFLite
converter = tf.lite.TFLiteConverter.from_saved_model("models/mobilefacenet_saved_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]   # fp16 quantisation
tflite_model = converter.convert()

with open("models/mobilefacenet.tflite", "wb") as f:
    f.write(tflite_model)
print(f"Saved {len(tflite_model)//1024} KB TFLite model")
```

Expected output: `~4–8 MB` fp32, `~2–4 MB` with quantisation.

---

## React Native Integration

```
React Native (JS/TS)
        │
        ▼
Native Module (Kotlin / Swift)
        │  — JNI / Obj-C bridge
        ▼
TFLite Inference + OpenCV / CameraX
```

### Key integration points

**Face Registration** — `registerFace(userId, imageBase64[])` on the native side; embeddings stored as SQLite BLOB or `.npz` in app-private storage.

**Verification** — `verifyFace(userId, imageBase64)` → `{authenticated, confidence}`.

**Liveness** — Feed frames from `react-native-vision-camera` to the native liveness module. `ChallengeManager` lives on native side; JS receives prompt strings and pass/fail events.

**Model shipping**
```
android/app/src/main/assets/mobilefacenet.tflite
ios/YourApp/mobilefacenet.tflite
```

**Recommended libraries**
- Android: `org.tensorflow:tensorflow-lite`, `com.google.mediapipe:tasks-vision`
- iOS: `TensorFlowLiteSwift`, `MediaPipeTasksVision`
- Camera: `react-native-vision-camera` (frame processors)

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│                     app.py                      │
│            (CLI — argparse dispatcher)          │
└──────────┬───────────────────────┬──────────────┘
           │                       │
   ┌───────▼──────────┐   ┌───────▼─────────────┐
   │  face_recognition │   │  liveness_detection  │
   │                  │   │                      │
   │  model_loader.py │   │  detector.py         │
   │  ┌─ ONNX  ←────── ── ── (default, pretrained│
   │  ├─ TFLite        │   │   InsightFace model) │
   │  └─ TF/Keras      │   │  EAR blink detection │
   │                  │   │  Yaw head-turn        │
   │  registration.py │   │                      │
   │  detect + embed  │   │  challenge.py         │
   │                  │   │  BLINK / TURN_LEFT /  │
   │  verification.py │   │  TURN_RIGHT           │
   │  cosine sim      │   │  ChallengeManager     │
   │                  │   │  (randomised sequence)│
   │  embeddings.py   │   │                      │
   │  .npz storage    │   └──────────────────────┘
   └──────────────────┘
```

### Design decisions

- **ONNX-first for local use**: pretrained InsightFace MobileFaceNet is shipped as ONNX. No GPU, no CUDA, runs everywhere via `onnxruntime`.
- **NCHW auto-detection**: `model_loader` inspects the ONNX input shape and transparently transposes `(N,H,W,C)→(N,C,H,W)` for InsightFace models.
- **Cosine via dot product**: all embeddings are L2-normalised, so `cosine_sim(a,b) = a·b`. Gallery search = one matrix–vector multiply.
- **Multi-image registration**: stores multiple embeddings per user rather than averaging — preserves lighting/angle variation, improves recall.
- **EAR + yaw for liveness**: simple, fast, no 3D model needed. Robust to minor head movements.
- **Challenge randomisation**: shuffled each session to resist replay attacks.
