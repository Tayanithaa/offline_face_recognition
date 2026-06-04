import type {AuthOutcome, StoredEmbedding} from '../types';

/**
 * IAuthenticationService
 *
 * Contract for cosine-similarity matching between a live embedding
 * and all stored user embeddings.
 *
 * Phase 1 reference:
 *   face_recognition/verification.py — FaceVerification.verify()
 *
 * Matching spec:
 *   metric:    cosine similarity  (equivalent to dot product on L2-normalised vectors)
 *   threshold: 0.60
 *   strategy:  best match across all stored embeddings for all users
 */
export interface IAuthenticationService {
  /**
   * Match a live embedding against all stored embeddings.
   *
   * Algorithm (mirrors Phase 1):
   *   for each stored embedding e:
   *     score = dot(liveEmbedding, e.embedding)   // both are L2-normalised
   *   best  = max(score)
   *   if best >= THRESHOLD → success, return matched user
   *   else                 → failure
   *
   * @param liveEmbedding  - Float32Array(512) from IFaceRecognitionService
   * @param storedEmbeddings - All embeddings loaded from SQLite
   * @param livenessPass   - Whether liveness challenge was passed
   * @returns AuthOutcome with result, confidence, matched user, and log data
   */
  match(
    liveEmbedding: Float32Array,
    storedEmbeddings: StoredEmbedding[],
    livenessPass: boolean,
  ): Promise<AuthOutcome>;
}

/** Similarity threshold — must match Phase 1 exactly */
export const COSINE_THRESHOLD = 0.60;
