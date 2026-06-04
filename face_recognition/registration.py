"""
Face Registration Module
Handles enrolling new users by detecting faces, extracting MobileFaceNet
embeddings, and persisting them via EmbeddingStore.
"""

import os
import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .embeddings import EmbeddingStore
from .model_loader import load_mobilefacenet

logger = logging.getLogger(__name__)


class FaceRegistration:
    """
    Registers faces for a given user ID.

    Workflow:
        1. Detect face in each supplied image.
        2. Align and crop the face region.
        3. Run MobileFaceNet to produce a 128-d embedding.
        4. Persist the embedding via EmbeddingStore.

    Attributes:
        store:      EmbeddingStore for persistence.
        detector:   OpenCV Haar-cascade or DNN face detector.
        model:      Loaded MobileFaceNet inference function.
        input_size: Model input size (W, H).
    """

    INPUT_SIZE: Tuple[int, int] = (112, 112)

    def __init__(
        self,
        embeddings_dir: str = "embeddings",
        models_dir: str = "models",
    ):
        self.store = EmbeddingStore(embeddings_dir)
        self.model_fn = load_mobilefacenet(models_dir)
        self._detector = self._build_detector()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_from_images(
        self,
        user_id: str,
        image_paths: List[str],
        overwrite: bool = False,
    ) -> Tuple[bool, str, int]:
        """
        Register a user from a list of image file paths.

        Args:
            user_id:     Unique identifier for this person.
            image_paths: List of paths to JPEG/PNG face images.
            overwrite:   If True, delete any existing embeddings first.

        Returns:
            (success, message, num_registered)
        """
        if overwrite:
            self.store.delete(user_id)

        registered = 0
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                logger.warning("Cannot load image: %s", path)
                continue
            ok, msg = self._register_single(user_id, img)
            if ok:
                registered += 1
            else:
                logger.warning("Skipped %s: %s", path, msg)

        if registered == 0:
            return False, "No valid face found in any supplied image.", 0

        return True, f"Registered {registered} image(s) for '{user_id}'.", registered

    def register_from_frame(
        self,
        user_id: str,
        frame: np.ndarray,
    ) -> Tuple[bool, str]:
        """
        Register a user from a single BGR frame (e.g. from a webcam).

        Args:
            user_id: Unique identifier.
            frame:   BGR image as numpy array.

        Returns:
            (success, message)
        """
        return self._register_single(user_id, frame)

    def is_registered(self, user_id: str) -> bool:
        """Return True if user already has stored embeddings."""
        return user_id in self.store.list_users()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _register_single(
        self, user_id: str, bgr_frame: np.ndarray
    ) -> Tuple[bool, str]:
        face = self._detect_and_crop(bgr_frame)
        if face is None:
            return False, "No face detected."

        embedding = self._extract_embedding(face)
        self.store.append(user_id, embedding)
        return True, "Embedding stored."

    def _detect_and_crop(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect the largest face and return a cropped, resized BGR patch.
        Returns None if no face is found.
        """
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return None

        # Pick the largest detected face
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])

        # Add 20% margin around the face box
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(bgr.shape[1], x + w + margin_x)
        y2 = min(bgr.shape[0], y + h + margin_y)

        crop = bgr[y1:y2, x1:x2]
        return cv2.resize(crop, self.INPUT_SIZE)

    def _extract_embedding(self, face_bgr: np.ndarray) -> np.ndarray:
        """Run MobileFaceNet and return a normalised 128-d embedding."""
        # Normalise pixel values to [-1, 1]
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) - 127.5) / 128.0
        blob = np.expand_dims(blob, axis=0)          # (1, 112, 112, 3)

        embedding = self.model_fn(blob)              # (1, 128)
        embedding = embedding[0]                     # (128,)

        # L2 normalise so cosine similarity == dot product
        norm = np.linalg.norm(embedding)
        if norm > 1e-10:
            embedding /= norm
        return embedding

    @staticmethod
    def _build_detector() -> cv2.CascadeClassifier:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(cascade_path)
        if detector.empty():
            raise RuntimeError(
                f"Failed to load Haar cascade from {cascade_path}. "
                "Ensure opencv-python is correctly installed."
            )
        return detector
