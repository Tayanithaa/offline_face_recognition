"""
Challenge-Response Flow
Generates a randomised sequence of liveness challenges and validates them
in real-time using the LivenessDetector output.

Supported challenges:
    BLINK          — close both eyes
    TURN_LEFT      — turn head to the left
    TURN_RIGHT     — turn head to the right

A challenge sequence is presented one at a time; each must be completed
within a configurable timeout before the flow fails.
"""

import logging
import random
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional

from .detector import FrameAnalysis

logger = logging.getLogger(__name__)


class Challenge(Enum):
    BLINK      = auto()
    TURN_LEFT  = auto()
    TURN_RIGHT = auto()


# Human-readable prompt for each challenge
CHALLENGE_PROMPT: dict = {
    Challenge.BLINK:      "Please blink your eyes",
    Challenge.TURN_LEFT:  "Please turn your head LEFT",
    Challenge.TURN_RIGHT: "Please turn your head RIGHT",
}


@dataclass
class ChallengeResult:
    """Final result of a complete challenge-response session."""
    passed:             bool
    completed:          List[Challenge]   = field(default_factory=list)
    failed_at:          Optional[Challenge] = None
    total_time_seconds: float             = 0.0
    message:            str               = ""


class ChallengeManager:
    """
    Manages a randomised challenge-response sequence.

    Typical usage (with a webcam loop)::

        manager = ChallengeManager(num_challenges=3, timeout_per_challenge=5.0)
        manager.start()

        while capturing:
            analysis = detector.analyse(frame)
            status   = manager.update(analysis)

            if status == "prompt":
                print(manager.current_prompt())
            elif status == "passed":
                result = manager.result()
                break
            elif status == "failed":
                result = manager.result()
                break

    Args:
        num_challenges:         Number of challenges to present (1–3).
        timeout_per_challenge:  Seconds allowed per challenge.
        hold_frames:            Consecutive frames the signal must be held
                                before a challenge is counted as completed.
        shuffle:                Randomise challenge order each session.
    """

    # Minimum consecutive frames a signal must be sustained to count
    DEFAULT_HOLD_FRAMES: int   = 2
    DEFAULT_TIMEOUT:     float = 6.0

    def __init__(
        self,
        num_challenges: int   = 3,
        timeout_per_challenge: float = DEFAULT_TIMEOUT,
        hold_frames: int      = DEFAULT_HOLD_FRAMES,
        shuffle: bool         = True,
    ):
        self._num_challenges   = min(max(num_challenges, 1), len(Challenge))
        self._timeout          = timeout_per_challenge
        self._hold_frames      = hold_frames
        self._shuffle          = shuffle

        # Session state (initialised in start())
        self._sequence:   List[Challenge] = []
        self._index:      int             = 0
        self._completed:  List[Challenge] = []
        self._hold_count: int             = 0
        self._challenge_start: float      = 0.0
        self._session_start:   float      = 0.0
        self._active:     bool            = False
        self._result: Optional[ChallengeResult] = None

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start(self) -> List[str]:
        """
        Start a new challenge session.

        Returns:
            The ordered list of human-readable prompts for this session.
        """
        all_challenges = list(Challenge)
        if self._shuffle:
            random.shuffle(all_challenges)
        self._sequence  = all_challenges[: self._num_challenges]
        self._index     = 0
        self._completed = []
        self._hold_count = 0
        self._session_start   = time.time()
        self._challenge_start = time.time()
        self._active    = True
        self._result    = None

        logger.debug("Challenge sequence: %s", [c.name for c in self._sequence])
        return [CHALLENGE_PROMPT[c] for c in self._sequence]

    def update(self, analysis: FrameAnalysis) -> str:
        """
        Feed one frame's analysis into the challenge engine.

        Args:
            analysis: FrameAnalysis from LivenessDetector.analyse().

        Returns:
            One of:
              "prompt"   — still waiting; current_prompt() gives the instruction
              "passed"   — all challenges completed successfully
              "failed"   — timeout or no face detected too long
              "idle"     — session not started yet
        """
        if not self._active:
            return "idle"

        if not analysis.face_detected:
            # Treat a missing face as a timeout nudge but don't penalise immediately
            return "prompt"

        current = self._sequence[self._index]
        elapsed = time.time() - self._challenge_start

        # Check timeout
        if elapsed > self._timeout:
            return self._fail(current)

        # Check if the current challenge signal is present
        signal = self._signal_present(current, analysis)

        if signal:
            self._hold_count += 1
        else:
            self._hold_count = 0   # must be continuous

        if self._hold_count >= self._hold_frames:
            self._hold_count = 0
            self._completed.append(current)
            self._index += 1

            if self._index >= len(self._sequence):
                return self._pass()

            # Advance to next challenge
            self._challenge_start = time.time()

        return "prompt"

    def current_prompt(self) -> str:
        """Human-readable instruction for the current challenge."""
        if not self._active or self._index >= len(self._sequence):
            return ""
        return CHALLENGE_PROMPT[self._sequence[self._index]]

    def current_challenge(self) -> Optional[Challenge]:
        """The Challenge enum value currently being evaluated."""
        if not self._active or self._index >= len(self._sequence):
            return None
        return self._sequence[self._index]

    def progress(self) -> str:
        """E.g. '2 / 3'."""
        return f"{self._index} / {len(self._sequence)}"

    def time_remaining(self) -> float:
        """Seconds left for the current challenge."""
        if not self._active:
            return 0.0
        return max(0.0, self._timeout - (time.time() - self._challenge_start))

    def result(self) -> Optional[ChallengeResult]:
        """
        The final ChallengeResult, available once the session ends.
        Returns None while still in progress.
        """
        return self._result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _signal_present(challenge: Challenge, analysis: FrameAnalysis) -> bool:
        """Return True if the required liveness signal is active this frame."""
        if challenge == Challenge.BLINK:
            return analysis.eyes_closed
        if challenge == Challenge.TURN_LEFT:
            return analysis.head_turned_left
        if challenge == Challenge.TURN_RIGHT:
            return analysis.head_turned_right
        return False

    def _pass(self) -> str:
        total = time.time() - self._session_start
        self._active = False
        self._result = ChallengeResult(
            passed=True,
            completed=list(self._completed),
            total_time_seconds=round(total, 2),
            message="All challenges completed. Liveness confirmed.",
        )
        logger.info("Liveness PASSED in %.1fs", total)
        return "passed"

    def _fail(self, failed_at: Challenge) -> str:
        total = time.time() - self._session_start
        self._active = False
        self._result = ChallengeResult(
            passed=False,
            completed=list(self._completed),
            failed_at=failed_at,
            total_time_seconds=round(total, 2),
            message=f"Timed out on challenge: {CHALLENGE_PROMPT[failed_at]}",
        )
        logger.info("Liveness FAILED at %s after %.1fs", failed_at.name, total)
        return "failed"
