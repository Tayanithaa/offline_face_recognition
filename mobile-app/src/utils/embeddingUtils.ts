/**
 * embeddingUtils
 *
 * Serialisation helpers for 512-d Float32Array embeddings
 * stored as base64 BLOBs in SQLite.
 *
 * Phase 1 reference:
 *   face_recognition/embeddings.py — EmbeddingStore (numpy save/load)
 *
 * 512 floats × 4 bytes = 2048 bytes per embedding.
 */

export function float32ToBase64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer);
  let binary = '';
  for (let i = 0; i < bytes.byteLength; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

export function base64ToFloat32(b64: string): Float32Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

/**
 * L2-normalise a Float32Array in-place.
 * Mirrors Phase 1: embedding /= np.linalg.norm(embedding)
 */
export function l2Normalise(embedding: Float32Array): Float32Array {
  let norm = 0;
  for (let i = 0; i < embedding.length; i++) {
    norm += embedding[i] * embedding[i];
  }
  norm = Math.sqrt(norm);
  if (norm < 1e-10) return embedding;
  for (let i = 0; i < embedding.length; i++) {
    embedding[i] /= norm;
  }
  return embedding;
}

/**
 * Average a list of embeddings and L2-normalise the result.
 * Used during registration to produce a single representative embedding
 * from multiple captures (mirrors Phase 1 multi-frame enrolment).
 */
export function averageEmbeddings(embeddings: Float32Array[]): Float32Array {
  if (embeddings.length === 0) throw new Error('No embeddings to average');
  const dim = embeddings[0].length;
  const avg = new Float32Array(dim);
  for (const e of embeddings) {
    for (let i = 0; i < dim; i++) {
      avg[i] += e[i];
    }
  }
  for (let i = 0; i < dim; i++) {
    avg[i] /= embeddings.length;
  }
  return l2Normalise(avg);
}

/**
 * Cosine similarity between two L2-normalised vectors.
 * Mirrors Phase 1: np.dot(embedding_a, embedding_b)
 * Result range: [-1, 1] where 1 = identical, 0 = orthogonal.
 * Threshold for authentication: >= 0.60
 */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) return -1;
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}
