import type {ProcessedFrame} from '../types';

/**
 * imagePreprocessor
 *
 * Prepares a camera frame for MobileFaceNet inference.
 *
 * Phase 1 reference:
 *   face_recognition/registration.py — _extract_embedding()
 *     rgb  = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
 *     blob = (rgb.astype(np.float32) - 127.5) / 128.0
 *     blob = np.expand_dims(blob, axis=0)   # (1, 112, 112, 3)
 *
 * Module 2 will implement the body of toModelTensor() using
 * expo-image-manipulator for crop/resize and manual pixel normalisation.
 *
 * ─── MODULE 2 INTEGRATION POINT ─────────────────────────────────────────────
 */

export const MODEL_INPUT_SIZE = 112;

/**
 * Crop, resize to 112×112, and convert a photo file path to a
 * Float32Array tensor of shape [1, 3, 112, 112] normalised to [-1, 1].
 *
 * @param photoPath - Absolute file path from VisionCamera takePhoto()
 * @returns ProcessedFrame ready for IFaceRecognitionService.generateEmbedding()
 */
export async function toModelTensor(photoPath: string): Promise<ProcessedFrame> {
  /*
   * MODULE 2 IMPLEMENTATION STEPS:
   *
   * 1. Use expo-image-manipulator to resize the photo to 112×112:
   *      const resized = await manipulateAsync(
   *        photoPath,
   *        [{resize: {width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE}}],
   *        {compress: 1, format: SaveFormat.JPEG, base64: true},
   *      );
   *
   * 2. Decode base64 JPEG to raw RGB pixel bytes.
   *
   * 3. Normalise: pixel = (value - 127.5) / 128.0   → range [-1, 1]
   *
   * 4. Build Float32Array in [1, 3, H, W] (channel-first) layout:
   *      for each pixel (h, w):
   *        tensor[0 * H * W + h * W + w] = R_normalised
   *        tensor[1 * H * W + h * W + w] = G_normalised
   *        tensor[2 * H * W + h * W + w] = B_normalised
   *
   * 5. Return {tensor, width: 112, height: 112}
   */

  // Stub for Module 1 — returns a zero tensor
  const tensor = new Float32Array(1 * 3 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE);
  return {tensor, width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE};
}
