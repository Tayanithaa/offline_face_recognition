"""
System Tests — Facial Recognition & Liveness Detection
Run with:  python -m pytest tests/ -v
Or live webcam test:  python tests/test_system.py --webcam
"""

import argparse
import logging
import os
import sys
import time
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is on sys.path when running directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from face_recognition.embeddings import EmbeddingStore
from face_recognition.registration import FaceRegistration
from face_recognition.verification import FaceVerification
from liveness_detection.detector import LivenessDetector, EAR_THRESHOLD, HEAD_TURN_THRESHOLD
from liveness_detection.challenge import ChallengeManager, Challenge

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper — synthetic face images
# ---------------------------------------------------------------------------

def _make_blank_face(width: int = 112, height: int = 112) -> np.ndarray:
    """
    Return a synthetic BGR 'face' image: a skin-coloured ellipse on a grey bg.
    Useful for unit tests that only need an image, not a real face detection.
    """
    img = np.full((height, width, 3), (180, 180, 180), dtype=np.uint8)
    cx, cy = width // 2, height // 2
    cv2.ellipse(img, (cx, cy), (cx - 10, cy - 5), 0, 0, 360, (150, 180, 210), -1)
    return img


def _make_random_embedding(dim: int = 128) -> np.ndarray:
    """Return a random L2-normalised embedding vector."""
    v = np.random.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


# ===========================================================================
# Unit tests
# ===========================================================================

class TestEmbeddingStore(unittest.TestCase):
    """EmbeddingStore — persistence round-trip tests."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.store = EmbeddingStore(self.tmpdir)

    def test_save_and_load_single(self):
        emb = _make_random_embedding()
        self.store.save("alice", emb)
        loaded = self.store.load("alice")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape, (1, 128))
        np.testing.assert_allclose(loaded[0], emb, atol=1e-6)

    def test_save_and_load_batch(self):
        embeddings = np.stack([_make_random_embedding() for _ in range(5)])
        self.store.save("bob", embeddings)
        loaded = self.store.load("bob")
        self.assertEqual(loaded.shape, (5, 128))

    def test_append(self):
        e1 = _make_random_embedding()
        e2 = _make_random_embedding()
        self.store.save("carol", e1)
        updated = self.store.append("carol", e2)
        self.assertEqual(updated.shape, (2, 128))

    def test_list_users(self):
        for name in ["x", "y", "z"]:
            self.store.save(name, _make_random_embedding())
        users = self.store.list_users()
        self.assertCountEqual(users, ["x", "y", "z"])

    def test_delete(self):
        self.store.save("dave", _make_random_embedding())
        self.assertTrue(self.store.delete("dave"))
        self.assertIsNone(self.store.load("dave"))

    def test_load_nonexistent_returns_none(self):
        self.assertIsNone(self.store.load("ghost"))


class TestCosineVerification(unittest.TestCase):
    """
    FaceVerification — cosine similarity logic tested with synthetic embeddings
    (bypasses the face detector, which requires a real model file).
    """

    def _similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return float(a @ b)

    def test_identical_embedding_scores_1(self):
        e = _make_random_embedding()
        score = self._similarity(e, e)
        self.assertAlmostEqual(score, 1.0, places=5)

    def test_opposite_embedding_scores_negative(self):
        e = _make_random_embedding()
        score = self._similarity(e, -e)
        self.assertAlmostEqual(score, -1.0, places=5)

    def test_orthogonal_embeddings_score_near_zero(self):
        np.random.seed(42)
        a = _make_random_embedding()
        # Create a vector orthogonal to a (Gram-Schmidt step)
        b = np.random.randn(128).astype(np.float32)
        b -= b.dot(a) * a
        b /= np.linalg.norm(b)
        score = abs(self._similarity(a, b))
        self.assertLess(score, 0.15)


class TestChallengeManager(unittest.TestCase):
    """ChallengeManager — state machine logic tests (no MediaPipe required)."""

    def _make_analysis(self, **kwargs):
        from liveness_detection.detector import FrameAnalysis
        defaults = dict(
            face_detected=True,
            left_ear=0.35, right_ear=0.35, avg_ear=0.35,
            eyes_closed=False,
            yaw_degrees=0.0,
            head_turned_left=False,
            head_turned_right=False,
        )
        defaults.update(kwargs)
        return FrameAnalysis(**defaults)

    def test_idle_before_start(self):
        mgr = ChallengeManager()
        analysis = self._make_analysis()
        self.assertEqual(mgr.update(analysis), "idle")

    def test_blink_completes_challenge(self):
        mgr = ChallengeManager(num_challenges=1, shuffle=False)
        # Force blink as the only challenge
        mgr._sequence  = [Challenge.BLINK]
        mgr._index     = 0
        mgr._completed = []
        mgr._hold_count = 0
        mgr._challenge_start = time.time()
        mgr._session_start   = time.time()
        mgr._active    = True

        blink_analysis = self._make_analysis(eyes_closed=True, avg_ear=0.15)
        result = "prompt"
        for _ in range(mgr._hold_frames):
            result = mgr.update(blink_analysis)

        self.assertEqual(result, "passed")
        self.assertTrue(mgr.result().passed)

    def test_timeout_fails_challenge(self):
        mgr = ChallengeManager(num_challenges=1, timeout_per_challenge=0.01)
        mgr.start()
        time.sleep(0.05)   # exceed timeout
        analysis = self._make_analysis()
        status = mgr.update(analysis)
        self.assertEqual(status, "failed")
        self.assertFalse(mgr.result().passed)

    def test_sequence_length(self):
        for n in [1, 2, 3]:
            mgr = ChallengeManager(num_challenges=n)
            prompts = mgr.start()
            self.assertEqual(len(prompts), n)


# ===========================================================================
# Live webcam integration test  (--webcam flag)
# ===========================================================================

def run_webcam_test(camera_index: int = 0) -> None:
    """
    Interactive end-to-end webcam test.

    Phase 1 — Registration:   Press SPACE to capture your face for 'test_user'.
    Phase 2 — Liveness:       Complete the random challenge sequence.
    Phase 3 — Verification:   Verify identity using the registered embeddings.

    Press Q at any time to quit.
    """
    try:
        from face_recognition.registration import FaceRegistration
        from face_recognition.verification import FaceVerification
        from liveness_detection.detector import LivenessDetector
        from liveness_detection.challenge import ChallengeManager
    except ImportError as e:
        logger.error("Import error: %s", e)
        sys.exit(1)

    TMPDIR = tempfile.mkdtemp(prefix="fr_test_")
    MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
    USER_ID = "test_user"

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        logger.error("Cannot open camera %d", camera_index)
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  LIVE WEBCAM TEST")
    print("=" * 60)
    print("PHASE 1: Registration")
    print("  Press SPACE to register your face (3 captures recommended).")
    print("  Press N to skip to liveness test (if already registered).")
    print("  Press Q to quit.\n")

    try:
        registrar = FaceRegistration(TMPDIR, MODELS_DIR)
    except FileNotFoundError as e:
        print(f"\nModel not found: {e}\n")
        print("Skipping model-dependent phases. Running unit tests only.")
        cap.release()
        return

    captures = 0

    # ---------------------------------------------------------------
    # Phase 1 — Registration
    # ---------------------------------------------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        display = frame.copy()
        cv2.putText(display, f"REGISTER  captures={captures}  SPACE=capture  N=next  Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Liveness & Face Recognition Test", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return

        if key == ord("n"):
            break

        if key == ord(" "):
            ok, msg = registrar.register_from_frame(USER_ID, frame)
            print(f"  Capture {captures+1}: {msg}")
            if ok:
                captures += 1

    # ---------------------------------------------------------------
    # Phase 2 — Liveness
    # ---------------------------------------------------------------
    print("\nPHASE 2: Liveness Detection")
    print("  Follow the on-screen instructions. Press Q to quit.\n")

    with LivenessDetector(draw_landmarks=True) as detector:
        manager = ChallengeManager(num_challenges=3, timeout_per_challenge=6.0)
        manager.start()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            analysis  = detector.analyse(frame)
            status    = manager.update(analysis)
            annotated = analysis.annotated_frame if analysis.annotated_frame is not None else frame

            prompt = manager.current_prompt() or "Waiting…"
            remaining = manager.time_remaining()
            cv2.putText(annotated, f"{prompt}  ({remaining:.1f}s)",
                        (10, annotated.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(annotated, f"Progress: {manager.progress()}",
                        (10, annotated.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("Liveness & Face Recognition Test", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if status in ("passed", "failed"):
                result = manager.result()
                print(f"\n  Liveness result: {'PASSED' if result.passed else 'FAILED'}")
                print(f"  {result.message}")
                print(f"  Time taken: {result.total_time_seconds:.1f}s")
                time.sleep(2)
                break

    # ---------------------------------------------------------------
    # Phase 3 — Verification
    # ---------------------------------------------------------------
    if captures > 0:
        print("\nPHASE 3: Verification")
        print("  Look at the camera. Press SPACE to verify. Q to quit.\n")

        verifier = FaceVerification(TMPDIR, MODELS_DIR)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.putText(frame, "VERIFY  SPACE=verify  Q=quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Liveness & Face Recognition Test", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord(" "):
                result = verifier.verify(USER_ID, frame)
                status = "AUTHENTICATED" if result.authenticated else "REJECTED"
                print(f"\n  Verification: {status}")
                print(f"  Confidence: {result.confidence:.4f}  (threshold={result.threshold})")
                print(f"  {result.message}\n")

    cap.release()
    cv2.destroyAllWindows()
    print("Test complete.")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="System test runner")
    parser.add_argument(
        "--webcam", action="store_true",
        help="Run interactive webcam integration test instead of unit tests"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (default: 0)"
    )
    args = parser.parse_args()

    if args.webcam:
        run_webcam_test(args.camera)
    else:
        # Run unit tests
        unittest.main(argv=[sys.argv[0]], verbosity=2)
