"""
Face Recognition Package
Provides face registration, embedding generation, and verification
using MobileFaceNet with cosine similarity matching.
"""

from .registration import FaceRegistration
from .verification import FaceVerification
from .embeddings import EmbeddingStore

__all__ = ["FaceRegistration", "FaceVerification", "EmbeddingStore"]
