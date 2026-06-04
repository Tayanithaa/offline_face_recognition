import type {IFaceRecognitionService} from '../IFaceRecognitionService';
import type {EmbeddingResult, ProcessedFrame} from '../../types';

/**
 * StubFaceRecognitionService
 *
 * Used in Module 1 only — returns a random 512-d normalised embedding
 * so all screens and flows can be exercised without real AI inference.
 *
 * REPLACE in Module 2 with OnnxFaceRecognitionService.
 */
export class StubFaceRecognitionService implements IFaceRecognitionService {
  private ready = false;

  async loadModel(): Promise<void> {
    await new Promise(r => setTimeout(r, 300));
    this.ready = true;
    console.log('[StubFaceRecognition] Stub model loaded.');
  }

  isReady(): boolean {
    return this.ready;
  }

  async generateEmbedding(_frame: ProcessedFrame): Promise<EmbeddingResult> {
    if (!this.ready) {
      return {success: false, error: 'Model not loaded'};
    }
    // Random 512-d L2-normalised vector
    const raw = new Float32Array(512).map(() => Math.random() - 0.5);
    const norm = Math.sqrt(raw.reduce((s, v) => s + v * v, 0));
    const embedding = raw.map(v => v / norm);
    return {success: true, embedding: new Float32Array(embedding)};
  }

  async dispose(): Promise<void> {
    this.ready = false;
  }
}
