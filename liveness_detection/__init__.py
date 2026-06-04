"""
Liveness Detection Package
Detects eye blinking, head-left, and head-right using MediaPipe Face Mesh.
Implements a randomised challenge-response flow to prevent spoofing.
"""

from .detector import LivenessDetector
from .challenge import ChallengeManager, Challenge, ChallengeResult

__all__ = ["LivenessDetector", "ChallengeManager", "Challenge", "ChallengeResult"]
