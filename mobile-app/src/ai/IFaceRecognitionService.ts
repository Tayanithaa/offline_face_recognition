import type {EmbeddingResult, ProcessedFrame} from '../types';

/**
 * IFaceRecognitionService
 *
 * Contract that Module 2 must implement when wiring the MobileFaceNet
 * ONNX model via onnxruntime-react-native.
 *
 * Phase 1 reference:
 *   face_recognition/model_loader.py   — load_mobilefacenet()
 *   face_recognition/registration.py   — _extract_embedding()
 *
 * Model spec:
 *   Input:  float32[1, 3, 112, 112]  — RGB, normalised to [-1, 1]
 *   Output: float32[1, 512]          — L2-normalised embedding
 *   File:   assets/models/mobilefacenet.onnx
 */
export interface IFaceRecognitionService {
  /**
   * Load the ONNX model into an InferenceSession.
   * Must be called once at app startup before any inference.
   */
  loadModel(): Promise<void>;

  /**
   * Returns true if the model is loaded and ready.
   */
  isReady(): boolean;

  /**
   * Generate a 512-dimensional face embedding from a pre-processed frame.
   *
   * @param frame - Tensor produced by ImagePreprocessor.toModelTensor()
   * @returns EmbeddingResult with a Float32Array(512) on success
   */
  generateEmbedding(frame: ProcessedFrame): Promise<EmbeddingResult>;

  /**
   * Release the ONNX InferenceSession and free native resources.
   */
  dispose(): Promise<void>;
}
