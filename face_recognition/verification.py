"""
Face Verification Module
Compares a live face embedding against all stored embeddings for a user
using cosine similarity. Also supports 1-to-N identification (who is this?).
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .embeddings import EmbeddingStore
from .registration import FaceRegistration

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Result of a 1-to-1 verification attempt."""
    authenticated: bool
    confidence: float       # 0.0 – 1.0  (cosine similarity to best match)
    user_id: str
    threshold: float
    message: str


@dataclass
class IdentificationResult:
    """Result of a 1-to-N identification attempt."""
    identified: bool
    best_user_id: Optional[str]
    confidence: float       # similarity to best matching user
    all_scores: Dict[str, float]   # {user_id: best_similarity}
    threshold: float
    message: str


class FaceVerification:
    """
    Verifies or identifies a face against stored embeddings.

    Attributes:
        store:        EmbeddingStore for loading persisted embeddings.
        registrar:    FaceRegistration for face detection & embedding extraction.
        threshold:    Cosine similarity threshold above which a match is accepted.
                      Default 0.60 is a safe starting point; tune per deployment.
    """

    DEFAULT_THRESHOLD: float = 0.60

    def __init__(
        self,
        embeddings_dir: str = "embeddings",
        models_dir: str = "models",
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.store = EmbeddingStore(embeddings_dir)
        self.registrar = FaceRegistration(embeddings_dir, models_dir)
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify(
        self,
        user_id: str,
        frame: np.ndarray,
    ) -> VerificationResult:
        """
        1-to-1 verification: does this frame match `user_id`?

        Args:
            user_id: The claimed identity.
            frame:   BGR frame from webcam or image file.

        Returns:
            VerificationResult with authenticated flag and confidence score.
        """
        stored = self.store.load(user_id)
        if stored is None:
            return VerificationResult(
                authenticated=False,
                confidence=0.0,
                user_id=user_id,
                threshold=self.threshold,
                message=f"User '{user_id}' is not registered.",
            )

        live_embedding = self._embed_frame(frame)
        if live_embedding is None:
            return VerificationResult(
                authenticated=False,
                confidence=0.0,
                user_id=user_id,
                threshold=self.threshold,
                message="No face detected in the provided frame.",
            )

        best_score = self._best_cosine(live_embedding, stored)
        authenticated = best_score >= self.threshold

        return VerificationResult(
            authenticated=authenticated,
            confidence=round(float(best_score), 4),
            user_id=user_id,
            threshold=self.threshold,
            message="Authentication successful." if authenticated else "Authentication failed.",
        )

    def identify(self, frame: np.ndarray) -> IdentificationResult:
        """
        1-to-N identification: who is in this frame?

        Compares the live face against every registered user and returns
        the best match if it exceeds the threshold.

        Args:
            frame: BGR frame from webcam or image file.

        Returns:
            IdentificationResult with the best matching user_id and scores.
        """
        all_users = self.store.load_all()

        if not all_users:
            return IdentificationResult(
                identified=False,
                best_user_id=None,
                confidence=0.0,
                all_scores={},
                threshold=self.threshold,
                message="No registered users in the database.",
            )

        live_embedding = self._embed_frame(frame)
        if live_embedding is None:
            return IdentificationResult(
                identified=False,
                best_user_id=None,
                confidence=0.0,
                all_scores={},
                threshold=self.threshold,
                message="No face detected in the provided frame.",
            )

        scores: Dict[str, float] = {}
        for uid, embeddings in all_users.items():
            scores[uid] = round(float(self._best_cosine(live_embedding, embeddings)), 4)

        best_uid = max(scores, key=scores.get)
        best_score = scores[best_uid]
        identified = best_score >= self.threshold

        return IdentificationResult(
            identified=identified,
            best_user_id=best_uid if identified else None,
            confidence=best_score,
            all_scores=scores,
            threshold=self.threshold,
            message=f"Identified as '{best_uid}'." if identified else "No match found.",
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _embed_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect face and return its normalised embedding, or None."""
        face = self.registrar._detect_and_crop(frame)
        if face is None:
            return None
        return self.registrar._extract_embedding(face)

    @staticmethod
    def _best_cosine(query: np.ndarray, gallery: np.ndarray) -> float:
        """
        Return the maximum cosine similarity between `query` (1-D, L2-normalised)
        and each row of `gallery` (N x 128, L2-normalised).

        Because both vectors are L2-normalised, cosine_similarity == dot product.
        """
        scores = gallery @ query          # (N,)
        return float(np.max(scores))
