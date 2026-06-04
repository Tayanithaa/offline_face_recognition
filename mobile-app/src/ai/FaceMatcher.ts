import type {IAuthenticationService} from './IAuthenticationService';
import {COSINE_THRESHOLD} from './IAuthenticationService';
import type {AuthOutcome, StoredEmbedding} from '../types';
import {userRepository} from '../db/userRepository';
import {authLogRepository} from '../db/authLogRepository';
import {generateId} from '../utils/idUtils';

/**
 * FaceMatcher
 *
 * Implements cosine similarity matching between a live embedding and
 * all stored user embeddings.
 *
 * Mirrors Phase 1 logic exactly:
 *   face_recognition/verification.py — FaceVerification.verify()
 *
 * Both live and stored embeddings are L2-normalised, so cosine similarity
 * reduces to a simple dot product.
 */
export class FaceMatcher implements IAuthenticationService {
  async match(
    liveEmbedding: Float32Array,
    storedEmbeddings: StoredEmbedding[],
    livenessPass: boolean,
  ): Promise<AuthOutcome> {
    const timestamp = Date.now();

    if (!livenessPass) {
      const outcome: AuthOutcome = {
        result: 'liveness_fail',
        confidence: undefined,
        threshold: COSINE_THRESHOLD,
        livenessPass: false,
        timestamp,
      };
      await this._logResult(null, 'liveness_fail', null, timestamp);
      return outcome;
    }

    if (storedEmbeddings.length === 0) {
      const outcome: AuthOutcome = {
        result: 'failure',
        confidence: 0,
        threshold: COSINE_THRESHOLD,
        livenessPass: true,
        timestamp,
      };
      await this._logResult(null, 'failure', 0, timestamp);
      return outcome;
    }

    let bestScore = -1;
    let bestUserId: string | null = null;

    for (const stored of storedEmbeddings) {
      const score = this._cosineSimilarity(liveEmbedding, stored.embedding);
      if (score > bestScore) {
        bestScore = score;
        bestUserId = stored.userId;
      }
    }

    const isMatch = bestScore >= COSINE_THRESHOLD;
    const matchedUser = isMatch && bestUserId
      ? await userRepository.getById(bestUserId)
      : undefined;

    const outcome: AuthOutcome = {
      result: isMatch ? 'success' : 'failure',
      matchedUser: matchedUser ?? undefined,
      confidence: bestScore,
      threshold: COSINE_THRESHOLD,
      livenessPass: true,
      timestamp,
    };

    await this._logResult(
      isMatch ? bestUserId : null,
      outcome.result,
      bestScore,
      timestamp,
    );

    return outcome;
  }

  /**
   * Dot product of two L2-normalised vectors = cosine similarity.
   * Matches Phase 1: np.dot(embedding_a, embedding_b)
   */
  private _cosineSimilarity(a: Float32Array, b: Float32Array): number {
    if (a.length !== b.length) return -1;
    let dot = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
    }
    return dot;
  }

  private async _logResult(
    userId: string | null,
    result: AuthOutcome['result'],
    confidence: number | null,
    timestamp: number,
  ): Promise<void> {
    try {
      await authLogRepository.insert({
        id: generateId(),
        userId,
        result,
        confidence,
        timestamp,
        synced: 0,
      });
    } catch (err) {
      console.error('[FaceMatcher] Failed to write auth log:', err);
    }
  }
}
