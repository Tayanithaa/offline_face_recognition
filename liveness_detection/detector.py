"""
Liveness Detector
Uses MediaPipe FaceLandmarker (Tasks API, mediapipe >= 0.10) to detect:
  - Eye blink   (EAR threshold on both eyes)
  - Head left   (yaw angle from nose tip vs ear landmarks)
  - Head right  (same, opposite direction)

All processing is fully offline — requires face_landmarker.task in models/.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MediaPipe lazy import — supports Tasks API (mediapipe >= 0.10.14)
# ---------------------------------------------------------------------------
_MP_AVAILABLE = False
_FaceLandmarker = None
_FaceLandmarkerOptions = None
_BaseOptions = None
_VisionRunningMode = None
_MP_IMAGE = None

try:
    from mediapipe.tasks.python.core.base_options import BaseOptions as _BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker as _FaceLandmarker,
        FaceLandmarkerOptions as _FaceLandmarkerOptions,
        RunningMode as _VisionRunningMode,
    )
    import mediapipe as _mp_module
    _MP_IMAGE = _mp_module.Image
    _MP_AVAILABLE = True
except Exception as _mp_err:
    logger.warning("MediaPipe Tasks API not available: %s", _mp_err)


# ---------------------------------------------------------------------------
# Landmark indices (same 478-point model as before)
# ---------------------------------------------------------------------------

LEFT_EYE_VERTICAL_1  = (159, 145)
LEFT_EYE_VERTICAL_2  = (158, 153)
LEFT_EYE_HORIZONTAL  = (33,  133)

RIGHT_EYE_VERTICAL_1 = (386, 374)
RIGHT_EYE_VERTICAL_2 = (385, 380)
RIGHT_EYE_HORIZONTAL = (362, 263)

NOSE_TIP      = 1
LEFT_EAR_IDX  = 234
RIGHT_EAR_IDX = 454

EAR_THRESHOLD       = 0.22
HEAD_TURN_THRESHOLD = 18.0

# Default model path (relative to project root or absolute)
_DEFAULT_MODEL_PATHS = [
    os.path.join(os.path.dirname(__file__), "..", "models", "face_landmarker.task"),
    "models/face_landmarker.task",
    "face_landmarker.task",
]


@dataclass
class FrameAnalysis:
    """Per-frame liveness signal snapshot."""
    face_detected:     bool  = False
    left_ear:          float = 0.0
    right_ear:         float = 0.0
    avg_ear:           float = 0.0
    eyes_closed:       bool  = False
    yaw_degrees:       float = 0.0
    head_turned_left:  bool  = False
    head_turned_right: bool  = False
    annotated_frame:   Optional[np.ndarray] = field(default=None, repr=False)


class LivenessDetector:
    """
    Processes video frames to detect blink, head-left, and head-right signals.

    Usage:
        detector = LivenessDetector()
        with detector:
            while capturing:
                analysis = detector.analyse(frame)

    Args:
        model_path:          Path to face_landmarker.task — auto-discovered
                             from models/ if not provided.
        ear_threshold:       EAR value below which eyes are considered closed.
        head_turn_threshold: Yaw degrees required to count as a head turn.
        draw_landmarks:      Annotate the frame with debug overlays.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        ear_threshold: float       = EAR_THRESHOLD,
        head_turn_threshold: float = HEAD_TURN_THRESHOLD,
        draw_landmarks: bool       = True,
    ):
        if not _MP_AVAILABLE:
            raise ImportError(
                "mediapipe >= 0.10.14 is required for liveness detection.\n"
                "Install it with:  pip install 'mediapipe>=0.10.14'"
            )
        self.ear_threshold       = ear_threshold
        self.head_turn_threshold = head_turn_threshold
        self.draw_landmarks      = draw_landmarks
        self._model_path         = self._resolve_model(model_path)
        self._landmarker         = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "LivenessDetector":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def open(self) -> None:
        """Initialise the MediaPipe FaceLandmarker."""
        options = _FaceLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=self._model_path),
            running_mode=_VisionRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = _FaceLandmarker.create_from_options(options)
        logger.debug("FaceLandmarker opened with model: %s", self._model_path)

    def close(self) -> None:
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyse(self, bgr_frame: np.ndarray) -> FrameAnalysis:
        """
        Analyse a single BGR frame and return a FrameAnalysis.

        Args:
            bgr_frame: Frame from cv2.VideoCapture (BGR, uint8).

        Returns:
            FrameAnalysis with all liveness signals populated.
        """
        if self._landmarker is None:
            raise RuntimeError(
                "Detector is not open. Use 'with LivenessDetector()' or call .open()."
            )

        h, w = bgr_frame.shape[:2]

        # MediaPipe Tasks API expects RGB image
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = _MP_IMAGE(
            image_format=_mp_module.ImageFormat.SRGB,
            data=rgb,
        )

        result = self._landmarker.detect(mp_image)

        analysis = FrameAnalysis()

        if not result.face_landmarks:
            return analysis

        analysis.face_detected = True
        raw_lm = result.face_landmarks[0]   # first face

        # Convert normalised [0,1] landmarks to pixel coords
        pts = np.array(
            [(lm.x * w, lm.y * h) for lm in raw_lm], dtype=np.float32
        )

        # --- Eye Aspect Ratio ---
        analysis.left_ear  = self._ear(pts, LEFT_EYE_VERTICAL_1,  LEFT_EYE_VERTICAL_2,  LEFT_EYE_HORIZONTAL)
        analysis.right_ear = self._ear(pts, RIGHT_EYE_VERTICAL_1, RIGHT_EYE_VERTICAL_2, RIGHT_EYE_HORIZONTAL)
        analysis.avg_ear   = (analysis.left_ear + analysis.right_ear) / 2.0
        analysis.eyes_closed = analysis.avg_ear < self.ear_threshold

        # --- Yaw estimation ---
        analysis.yaw_degrees      = self._estimate_yaw(pts, w)
        analysis.head_turned_left  = analysis.yaw_degrees < -self.head_turn_threshold
        analysis.head_turned_right = analysis.yaw_degrees >  self.head_turn_threshold

        # --- Optional annotation ---
        if self.draw_landmarks:
            analysis.annotated_frame = self._draw(bgr_frame.copy(), pts, analysis)

        return analysis

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
        return float(np.linalg.norm(p1 - p2))

    def _ear(
        self,
        pts: np.ndarray,
        vert1: Tuple[int, int],
        vert2: Tuple[int, int],
        horiz: Tuple[int, int],
    ) -> float:
        v1 = self._dist(pts[vert1[0]], pts[vert1[1]])
        v2 = self._dist(pts[vert2[0]], pts[vert2[1]])
        h  = self._dist(pts[horiz[0]], pts[horiz[1]])
        return (v1 + v2) / (2.0 * h + 1e-6)

    @staticmethod
    def _estimate_yaw(pts: np.ndarray, frame_width: int) -> float:
        nose  = pts[NOSE_TIP]
        l_ear = pts[LEFT_EAR_IDX]
        r_ear = pts[RIGHT_EAR_IDX]
        dist_left  = nose[0] - l_ear[0]
        dist_right = r_ear[0] - nose[0]
        total = dist_left + dist_right
        if total < 1e-6:
            return 0.0
        asymmetry = (dist_right - dist_left) / total
        return float(asymmetry * 45.0)

    # ------------------------------------------------------------------
    # Annotation
    # ------------------------------------------------------------------

    def _draw(
        self,
        frame: np.ndarray,
        pts: np.ndarray,
        analysis: FrameAnalysis,
    ) -> np.ndarray:
        eye_color = (0, 0, 255) if analysis.eyes_closed else (0, 255, 0)
        cv2.putText(frame, f"EAR: {analysis.avg_ear:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_color, 2)

        direction = "LEFT" if analysis.head_turned_left else (
            "RIGHT" if analysis.head_turned_right else "CENTER"
        )
        yaw_color = (0, 165, 255) if direction != "CENTER" else (200, 200, 200)
        cv2.putText(frame, f"Yaw: {analysis.yaw_degrees:+.1f}° ({direction})", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, yaw_color, 2)

        # Nose tip dot
        cx, cy = int(pts[NOSE_TIP][0]), int(pts[NOSE_TIP][1])
        cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)

        return frame

    # ------------------------------------------------------------------
    # Model resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_model(model_path: Optional[str]) -> str:
        if model_path and os.path.exists(model_path):
            return model_path
        for candidate in _DEFAULT_MODEL_PATHS:
            resolved = os.path.abspath(candidate)
            if os.path.exists(resolved):
                return resolved
        raise FileNotFoundError(
            "face_landmarker.task not found.\n"
            "Run this from the project root, or download it:\n"
            "  curl -fL https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            " -o models/face_landmarker.task"
        )
