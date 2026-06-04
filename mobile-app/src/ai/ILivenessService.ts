import type {FrameAnalysis, LivenessStage} from '../types';

/**
 * ILivenessService
 *
 * Contract that Module 2 must implement when wiring the MediaPipe
 * FaceLandmarker model.
 *
 * Phase 1 reference:
 *   liveness_detection/detector.py  — LivenessDetector.analyse()
 *   liveness_detection/challenge.py — LivenessChallenge
 *
 * Model spec:
 *   File:         assets/models/face_landmarker.task
 *   Landmarks:    478 points (normalised [0,1] x/y/z)
 *   Liveness cues:
 *     Blink    — EAR (Eye Aspect Ratio) < 0.22
 *     Head yaw — |yaw| > 18° derived from nose/ear landmark asymmetry
 */
export interface ILivenessService {
  /**
   * Load and initialise the MediaPipe FaceLandmarker.
   * Must be called once before analyseFrame().
   */
  loadModel(): Promise<void>;

  /**
   * Returns true if the model is ready.
   */
  isReady(): boolean;

  /**
   * Analyse a single camera frame and return liveness signals.
   *
   * @param frameBase64 - Base64-encoded JPEG from VisionCamera
   * @returns FrameAnalysis mirroring Phase 1 FrameAnalysis dataclass
   *
   * Key outputs:
   *   eyesClosed       — EAR-based blink flag (threshold 0.22)
   *   headTurnedLeft   — yaw < -18°
   *   headTurnedRight  — yaw > +18°
   */
  analyseFrame(frameBase64: string): Promise<FrameAnalysis>;

  /**
   * Release native resources.
   */
  dispose(): Promise<void>;
}
