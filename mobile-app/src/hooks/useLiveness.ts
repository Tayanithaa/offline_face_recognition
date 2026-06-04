import {useState, useRef, useCallback, useEffect} from 'react';
import type {FrameAnalysis, LivenessState, LivenessStep} from '../types';

const LIVENESS_TIMEOUT_SECONDS = 15;
const REQUIRED_STEPS: LivenessStep[] = ['blink', 'turn_left', 'turn_right'];
const BLINK_CONSEC_FRAMES = 2;
const EAR_THRESHOLD = 0.22;
const YAW_THRESHOLD = 18;

const STEP_MESSAGES: Record<LivenessStep, string> = {
  blink: 'Please blink twice',
  turn_left: 'Turn your head to the LEFT',
  turn_right: 'Turn your head to the RIGHT',
};

/**
 * useLiveness
 *
 * State machine for the 3-step liveness challenge.
 * Mirrors Phase 1 challenge.py logic:
 *   BLINK → HEAD LEFT → HEAD RIGHT
 *
 * Usage (Module 2):
 *   const {livenessState, processFrame, reset} = useLiveness();
 *   // Feed frames from VisionCamera frame processor:
 *   processFrame(frameAnalysis);
 *
 * The CameraView frame processor (Module 2) will call processFrame()
 * with a real FrameAnalysis from ILivenessService.analyseFrame().
 */
export function useLiveness() {
  const [state, setState] = useState<LivenessState>({
    stage: 'waiting_face',
    stepsCompleted: [],
    remainingSeconds: LIVENESS_TIMEOUT_SECONDS,
    message: 'Position your face in the frame',
  });

  const stepsCompleted = useRef<LivenessStep[]>([]);
  const currentStepRef = useRef<number>(0);
  const blinkConsecRef = useRef(0);
  const eyesWereOpen = useRef(true);
  const headWasCenter = useRef(true);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const remainingRef = useRef(LIVENESS_TIMEOUT_SECONDS);
  const isFinished = useRef(false);

  // ── Timer ──────────────────────────────────────────────────────────────────
  const startTimer = useCallback(() => {
    if (timerRef.current) return;
    timerRef.current = setInterval(() => {
      remainingRef.current -= 1;
      if (remainingRef.current <= 0) {
        clearInterval(timerRef.current!);
        timerRef.current = null;
        isFinished.current = true;
        setState(s => ({
          ...s,
          stage: 'timeout',
          remainingSeconds: 0,
          message: 'Time expired. Please try again.',
        }));
      } else {
        setState(s => ({...s, remainingSeconds: remainingRef.current}));
      }
    }, 1000);
  }, []);

  const stopTimer = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  // ── Step advancement ───────────────────────────────────────────────────────
  const advanceStep = useCallback(
    (completedStep: LivenessStep) => {
      stepsCompleted.current = [...stepsCompleted.current, completedStep];
      currentStepRef.current += 1;

      if (currentStepRef.current >= REQUIRED_STEPS.length) {
        stopTimer();
        isFinished.current = true;
        setState({
          stage: 'passed',
          stepsCompleted: stepsCompleted.current,
          remainingSeconds: remainingRef.current,
          message: 'Liveness check passed ✓',
        });
      } else {
        const nextStep = REQUIRED_STEPS[currentStepRef.current];
        setState(s => ({
          ...s,
          stage: nextStep,
          stepsCompleted: stepsCompleted.current,
          message: STEP_MESSAGES[nextStep],
        }));
      }
    },
    [stopTimer],
  );

  // ── Frame processing ───────────────────────────────────────────────────────
  /**
   * Feed a FrameAnalysis from ILivenessService.analyseFrame() here.
   *
   * MODULE 2 INTEGRATION POINT:
   *   Wire VisionCamera frame processor → analyseFrame() → processFrame()
   */
  const processFrame = useCallback(
    (analysis: FrameAnalysis) => {
      if (isFinished.current) return;

      if (!analysis.faceDetected) {
        setState(s => ({...s, message: 'Position your face in the frame'}));
        return;
      }

      // Start the timer on first detected face
      startTimer();

      const currentStep = REQUIRED_STEPS[currentStepRef.current];

      if (currentStep === 'blink') {
        setState(s => ({...s, stage: 'blink', message: STEP_MESSAGES.blink}));

        // Detect blink: eyes close then reopen
        if (analysis.avgEar < EAR_THRESHOLD && eyesWereOpen.current) {
          eyesWereOpen.current = false;
          blinkConsecRef.current += 1;
        } else if (analysis.avgEar >= EAR_THRESHOLD) {
          eyesWereOpen.current = true;
          if (blinkConsecRef.current >= BLINK_CONSEC_FRAMES) {
            blinkConsecRef.current = 0;
            advanceStep('blink');
          }
        }
      } else if (currentStep === 'turn_left') {
        setState(s => ({
          ...s,
          stage: 'turn_left',
          message: STEP_MESSAGES.turn_left,
        }));
        if (analysis.yawDegrees < -YAW_THRESHOLD && headWasCenter.current) {
          headWasCenter.current = false;
        } else if (
          analysis.yawDegrees >= -YAW_THRESHOLD &&
          !headWasCenter.current
        ) {
          headWasCenter.current = true;
          advanceStep('turn_left');
        }
      } else if (currentStep === 'turn_right') {
        setState(s => ({
          ...s,
          stage: 'turn_right',
          message: STEP_MESSAGES.turn_right,
        }));
        if (analysis.yawDegrees > YAW_THRESHOLD && headWasCenter.current) {
          headWasCenter.current = false;
        } else if (
          analysis.yawDegrees <= YAW_THRESHOLD &&
          !headWasCenter.current
        ) {
          headWasCenter.current = true;
          advanceStep('turn_right');
        }
      }
    },
    [startTimer, advanceStep],
  );

  // ── Reset ──────────────────────────────────────────────────────────────────
  const reset = useCallback(() => {
    stopTimer();
    stepsCompleted.current = [];
    currentStepRef.current = 0;
    blinkConsecRef.current = 0;
    eyesWereOpen.current = true;
    headWasCenter.current = true;
    remainingRef.current = LIVENESS_TIMEOUT_SECONDS;
    isFinished.current = false;
    setState({
      stage: 'waiting_face',
      stepsCompleted: [],
      remainingSeconds: LIVENESS_TIMEOUT_SECONDS,
      message: 'Position your face in the frame',
    });
  }, [stopTimer]);

  // Cleanup on unmount
  useEffect(() => () => stopTimer(), [stopTimer]);

  return {livenessState: state, processFrame, reset};
}
