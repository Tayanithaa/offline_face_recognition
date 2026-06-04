// ─── User & Embedding ────────────────────────────────────────────────────────

export interface User {
  id: string;
  name: string;
  createdAt: number;
  updatedAt: number;
}

export interface StoredEmbedding {
  id: string;
  userId: string;
  /** Float32Array serialised to base64 for SQLite BLOB storage */
  embedding: Float32Array;
  capturedAt: number;
}

// ─── Liveness ────────────────────────────────────────────────────────────────

export type LivenessStep = 'blink' | 'turn_left' | 'turn_right';

export type LivenessStage =
  | 'idle'
  | 'waiting_face'
  | 'blink'
  | 'turn_left'
  | 'turn_right'
  | 'passed'
  | 'failed'
  | 'timeout';

export interface LivenessState {
  stage: LivenessStage;
  stepsCompleted: LivenessStep[];
  remainingSeconds: number;
  message: string;
}

/**
 * Per-frame signals produced by the MediaPipe wrapper (Module 2).
 * Mirrors the Python FrameAnalysis dataclass from Phase 1.
 */
export interface FrameAnalysis {
  faceDetected: boolean;
  leftEar: number;
  rightEar: number;
  avgEar: number;
  eyesClosed: boolean;
  yawDegrees: number;
  headTurnedLeft: boolean;
  headTurnedRight: boolean;
}

// ─── Face Recognition ────────────────────────────────────────────────────────

/** A single processed camera frame ready for model input */
export interface ProcessedFrame {
  /** Float32Array of shape [1, 3, 112, 112], normalised to [-1, 1] */
  tensor: Float32Array;
  width: number;
  height: number;
}

export interface EmbeddingResult {
  success: boolean;
  embedding?: Float32Array;
  error?: string;
}

// ─── Authentication ───────────────────────────────────────────────────────────

export type AuthResult = 'success' | 'failure' | 'liveness_fail';

export interface AuthOutcome {
  result: AuthResult;
  matchedUser?: User;
  confidence?: number;
  threshold: number;
  livenessPass: boolean;
  timestamp: number;
}

// ─── Auth Log ────────────────────────────────────────────────────────────────

export interface AuthLogEntry {
  id: string;
  userId: string | null;
  result: AuthResult;
  confidence: number | null;
  timestamp: number;
  synced: 0 | 1;
}

// ─── Navigation ──────────────────────────────────────────────────────────────

export type RootStackParamList = {
  Home: undefined;
  Registration: undefined;
  Verification: undefined;
};
