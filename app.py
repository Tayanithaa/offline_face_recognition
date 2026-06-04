"""
app.py — Main Entry Point
Secure Offline Facial Recognition and Liveness Detection System

Usage (no camera required — works in any environment):
    python app.py register    --user alice --images img1.jpg img2.jpg
    python app.py verify-image --user alice --image query.jpg
    python app.py demo                         # synthetic end-to-end test
    python app.py list-users

Usage (camera required — needs physical webcam):
    python app.py register-webcam --user alice
    python app.py verify          --user alice
    python app.py identify
    python app.py liveness
"""

import argparse
import logging
import os
import sys
import time
import tempfile

import cv2

from face_recognition import FaceRegistration, FaceVerification
from liveness_detection import LivenessDetector, ChallengeManager

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("app")

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR     = os.path.join(BASE_DIR, "models")
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings")


# ===========================================================================
# Sub-commands
# ===========================================================================

def cmd_register(args: argparse.Namespace) -> int:
    """Register a user from image files."""
    registrar = FaceRegistration(EMBEDDINGS_DIR, MODELS_DIR)
    success, message, count = registrar.register_from_images(
        user_id=args.user,
        image_paths=args.images,
        overwrite=args.overwrite,
    )
    print(f"\n{'✓' if success else '✗'}  {message}")
    return 0 if success else 1


def cmd_verify_image(args: argparse.Namespace) -> int:
    """Verify a user's identity from a single image file (no camera or liveness needed)."""
    img = cv2.imread(args.image)
    if img is None:
        print(f"✗  Cannot read image: {args.image}", file=sys.stderr)
        return 1
    verifier = FaceVerification(EMBEDDINGS_DIR, MODELS_DIR, threshold=args.threshold)
    result = verifier.verify(args.user, img)
    status = "AUTHENTICATED ✓" if result.authenticated else "REJECTED ✗"
    print(f"\n  {status}")
    print(f"  Confidence : {result.confidence:.4f}")
    print(f"  Threshold  : {result.threshold}")
    print(f"  Message    : {result.message}")
    return 0 if result.authenticated else 1


def cmd_demo(_args: argparse.Namespace) -> int:
    """
    End-to-end demo using synthetic face crops — no camera, no real photos required.

    Steps:
      1. Generate two sets of synthetic 112×112 BGR face images (alice & bob)
         by simulating a plausible face region with random pixel variation.
      2. Register both users.
      3. Verify alice-vs-alice (same identity → should AUTHENTICATE).
      4. Verify alice-vs-bob  (different identity → should REJECT).
      5. Show results and exit.

    Note: The bundled model has RANDOM weights (not trained), so embeddings are
    random unit vectors. Same-identity verification will often fail with random
    weights — replace `models/mobilefacenet.tflite` with a pretrained checkpoint
    to get real accuracy. The demo still exercises every layer of the pipeline.
    """
    import numpy as np
    import shutil

    DEMO_DIR = os.path.join(EMBEDDINGS_DIR, "_demo_tmp")
    os.makedirs(DEMO_DIR, exist_ok=True)

    rng = np.random.default_rng(42)

    def _make_face_image(seed_color: tuple[int, int, int], noise: float = 20.0) -> np.ndarray:
        """Return a plausible 112×112 BGR image with a skin-toned ellipse + noise."""
        img = np.zeros((112, 112, 3), dtype=np.uint8)
        # Background
        img[:] = (30, 30, 30)
        # Face ellipse — approximate skin colour
        cx, cy, rx, ry = 56, 56, 38, 50
        Y, X = np.ogrid[:112, :112]
        mask = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
        face = np.array(seed_color, dtype=np.float32)
        noise_map = rng.normal(0, noise, (112, 112, 3))
        img[mask] = np.clip(face + noise_map[mask], 0, 255).astype(np.uint8)
        return img

    registrar = FaceRegistration(DEMO_DIR, MODELS_DIR)
    verifier  = FaceVerification(DEMO_DIR, MODELS_DIR, threshold=0.60)

    print("\n── Demo: Secure Offline Facial Recognition Pipeline ─────────────────")
    print("   (using synthetic face images; replace the TFLite model for real accuracy)\n")

    # --- Register alice (5 captures, same seed colour, different noise) ---
    print("Step 1/4  Registering 'alice' (5 synthetic captures)…")
    for i in range(5):
        frame = _make_face_image((180, 130, 100))
        ok, msg = registrar.register_from_frame("alice", frame)
        print(f"  capture {i+1}: {msg}")

    # --- Register bob (5 captures, visibly different skin tone) ---
    print("\nStep 2/4  Registering 'bob' (5 synthetic captures)…")
    for i in range(5):
        frame = _make_face_image((90, 70, 60))
        ok, msg = registrar.register_from_frame("bob", frame)
        print(f"  capture {i+1}: {msg}")

    # --- Verify alice-vs-alice ---
    print("\nStep 3/4  Verifying alice → alice (expect: AUTHENTICATE)…")
    query_alice = _make_face_image((180, 130, 100))
    r = verifier.verify("alice", query_alice)
    print(f"  {'✓ AUTHENTICATED' if r.authenticated else '✗ REJECTED'}"
          f"  confidence={r.confidence:.4f}  threshold={r.threshold}")
    print(f"  {r.message}")

    # --- Verify alice-vs-bob ---
    print("\nStep 4/4  Verifying alice → bob (expect: REJECT)…")
    query_bob = _make_face_image((90, 70, 60))
    r2 = verifier.verify("alice", query_bob)
    print(f"  {'✓ AUTHENTICATED' if r2.authenticated else '✗ REJECTED'}"
          f"  confidence={r2.confidence:.4f}  threshold={r2.threshold}")
    print(f"  {r2.message}")

    # --- Clean up demo embeddings ---
    shutil.rmtree(DEMO_DIR, ignore_errors=True)

    print("\n─────────────────────────────────────────────────────────────────────")
    print("Pipeline exercised successfully ✓")
    print("Replace models/mobilefacenet.tflite with a pretrained checkpoint")
    print("to get real face discrimination accuracy.")
    return 0


def cmd_register_webcam(args: argparse.Namespace) -> int:
    """Interactively register a user via webcam."""
    registrar = FaceRegistration(EMBEDDINGS_DIR, MODELS_DIR)
    cap = _open_camera(args.camera)

    print(f"\nRegistering '{args.user}' via webcam.")
    print("Press SPACE to capture, N to finish, Q to cancel.\n")

    captured = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        disp = frame.copy()
        cv2.putText(disp, f"Captures: {captured}  SPACE=save  N=done  Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("Registration", disp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("n"):
            break
        if key == ord(" "):
            ok, msg = registrar.register_from_frame(args.user, frame)
            print(f"  [{captured+1}] {msg}")
            if ok:
                captured += 1

    cap.release()
    cv2.destroyAllWindows()
    if captured:
        print(f"\nRegistered {captured} capture(s) for '{args.user}'.")
        return 0
    print("\nNo captures saved.")
    return 1


def cmd_verify(args: argparse.Namespace) -> int:
    """
    1-to-1 verification via webcam.
    Combines a liveness check followed by face verification.
    """
    verifier = FaceVerification(EMBEDDINGS_DIR, MODELS_DIR, threshold=args.threshold)
    cap      = _open_camera(args.camera)

    # --- Step 1: Liveness ---
    if not args.skip_liveness:
        print(f"\nStep 1/2: Liveness check for '{args.user}'")
        liveness_ok = _run_liveness_flow(cap)
        if not liveness_ok:
            cap.release()
            cv2.destroyAllWindows()
            print("\n✗  Liveness check FAILED. Verification aborted.")
            return 1
        print("✓  Liveness confirmed.\n")

    # --- Step 2: Verification ---
    print(f"Step 2/2: Verifying identity as '{args.user}'")
    print("Press SPACE to capture and verify, Q to quit.\n")

    exit_code = 1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, f"Verify '{args.user}'  SPACE=verify  Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("Verification", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord(" "):
            result = verifier.verify(args.user, frame)
            status = "AUTHENTICATED ✓" if result.authenticated else "REJECTED ✗"
            print(f"\n  {status}")
            print(f"  Confidence : {result.confidence:.4f}")
            print(f"  Threshold  : {result.threshold}")
            print(f"  Message    : {result.message}\n")
            exit_code = 0 if result.authenticated else 1
            time.sleep(2)
            break

    cap.release()
    cv2.destroyAllWindows()
    return exit_code


def cmd_identify(args: argparse.Namespace) -> int:
    """1-to-N identification via webcam."""
    verifier = FaceVerification(EMBEDDINGS_DIR, MODELS_DIR, threshold=args.threshold)
    cap      = _open_camera(args.camera)

    print("\n1-to-N Identification — press SPACE to identify, Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, "Identify  SPACE=identify  Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("Identification", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord(" "):
            result = verifier.identify(frame)
            if result.identified:
                print(f"\n  Identified: '{result.best_user_id}'  (confidence={result.confidence:.4f})")
            else:
                print(f"\n  No match found. Best: '{result.best_user_id}' at {result.confidence:.4f}")
            print(f"  All scores: {result.all_scores}\n")

    cap.release()
    cv2.destroyAllWindows()
    return 0


def cmd_liveness(_args: argparse.Namespace) -> int:
    """Run a standalone liveness challenge-response session."""
    cap = _open_camera(_args.camera)
    result_ok = _run_liveness_flow(cap, num_challenges=3)
    cap.release()
    cv2.destroyAllWindows()
    if result_ok:
        print("\n✓  Liveness CONFIRMED.")
        return 0
    print("\n✗  Liveness FAILED.")
    return 1


def cmd_list_users(_args: argparse.Namespace) -> int:
    """List all registered users."""
    from face_recognition.embeddings import EmbeddingStore
    store = EmbeddingStore(EMBEDDINGS_DIR)
    users = store.list_users()
    if not users:
        print("No users registered.")
    else:
        print(f"\nRegistered users ({len(users)}):")
        for u in sorted(users):
            embs = store.load(u)
            print(f"  {u}  — {embs.shape[0]} embedding(s)")
    return 0


# ===========================================================================
# Shared helpers
# ===========================================================================

def _open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        logger.error(
            "Cannot open camera index %d.\n"
            "  • If running in a headless/cloud environment (e.g. Replit), "
            "no physical camera is available.\n"
            "  • Use camera-free commands instead:\n"
            "      python app.py register --user NAME --images img1.jpg img2.jpg\n"
            "      python app.py verify-image --user NAME --image query.jpg\n"
            "      python app.py demo",
            index,
        )
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def _run_liveness_flow(cap: cv2.VideoCapture, num_challenges: int = 3) -> bool:
    """
    Run a full challenge-response flow and return True if passed.
    Renders the annotated frame with instructions in a window.
    """
    with LivenessDetector(draw_landmarks=True) as detector:
        manager = ChallengeManager(num_challenges=num_challenges, timeout_per_challenge=6.0)
        manager.start()
        print(f"Liveness challenge started — {num_challenges} challenge(s). Press Q to abort.\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                return False

            analysis = detector.analyse(frame)
            status   = manager.update(analysis)

            display = analysis.annotated_frame if analysis.annotated_frame is not None else frame

            prompt    = manager.current_prompt() or ""
            remaining = manager.time_remaining()
            h = display.shape[0]

            cv2.putText(display, f"{prompt}  [{remaining:.1f}s left]",
                        (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display, f"Progress: {manager.progress()}",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            cv2.imshow("Liveness Detection", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return False

            if status == "passed":
                return True
            if status == "failed":
                print(f"  {manager.result().message}")
                return False


# ===========================================================================
# CLI
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Secure Offline Facial Recognition & Liveness Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    sub = p.add_subparsers(dest="command", required=True)

    # ── Camera-free commands ────────────────────────────────────────────────
    # register (file)
    r = sub.add_parser("register", help="Register a user from image files (no camera)")
    r.add_argument("--user", required=True, help="Unique user ID")
    r.add_argument("--images", nargs="+", required=True, help="Paths to face image files")
    r.add_argument("--overwrite", action="store_true", help="Replace existing embeddings")

    # verify-image
    vi = sub.add_parser("verify-image",
                        help="Verify a user from a single image file (no camera, no liveness)")
    vi.add_argument("--user",      required=True, help="Claimed user ID")
    vi.add_argument("--image",     required=True, help="Path to query face image")
    vi.add_argument("--threshold", type=float, default=0.60, help="Cosine similarity threshold")

    # demo
    sub.add_parser("demo", help="End-to-end pipeline demo using synthetic images (no camera)")

    # list-users
    sub.add_parser("list-users", help="List all registered users")

    # ── Camera-required commands ─────────────────────────────────────────────
    # register-webcam
    rw = sub.add_parser("register-webcam",
                        help="Register a user interactively via webcam (camera required)")
    rw.add_argument("--user", required=True, help="Unique user ID")

    # verify
    v = sub.add_parser("verify",
                       help="Verify a user's identity via webcam with liveness (camera required)")
    v.add_argument("--user",          required=True, help="Claimed user ID")
    v.add_argument("--threshold",     type=float, default=0.60, help="Cosine similarity threshold")
    v.add_argument("--skip-liveness", action="store_true",      help="Skip liveness check")

    # identify
    i = sub.add_parser("identify", help="1-to-N identification via webcam (camera required)")
    i.add_argument("--threshold", type=float, default=0.60, help="Cosine similarity threshold")

    # liveness
    sub.add_parser("liveness", help="Run standalone liveness detection (camera required)")

    return p


def main() -> int:
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {
        "register":         cmd_register,
        "verify-image":     cmd_verify_image,
        "demo":             cmd_demo,
        "list-users":       cmd_list_users,
        "register-webcam":  cmd_register_webcam,
        "verify":           cmd_verify,
        "identify":         cmd_identify,
        "liveness":         cmd_liveness,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
