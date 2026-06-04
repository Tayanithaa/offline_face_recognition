import type {ILivenessService} from '../ILivenessService';
import type {FrameAnalysis} from '../../types';

/**
 * StubLivenessService
 *
 * Used in Module 1 only — immediately returns a "face detected, neutral"
 * analysis so the liveness state machine can be driven manually via UI.
 *
 * REPLACE in Module 2 with MediaPipeLivenessService.
 */
export class StubLivenessService implements ILivenessService {
  private ready = false;

  async loadModel(): Promise<void> {
    await new Promise(r => setTimeout(r, 200));
    this.ready = true;
    console.log('[StubLiveness] Stub model loaded.');
  }

  isReady(): boolean {
    return this.ready;
  }

  async analyseFrame(_frameBase64: string): Promise<FrameAnalysis> {
    return {
      faceDetected: true,
      leftEar: 0.30,
      rightEar: 0.30,
      avgEar: 0.30,
      eyesClosed: false,
      yawDegrees: 0,
      headTurnedLeft: false,
      headTurnedRight: false,
    };
  }

  async dispose(): Promise<void> {
    this.ready = false;
  }
}
