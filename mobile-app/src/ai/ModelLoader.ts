/**
 * ModelLoader
 *
 * Responsible for loading both AI models at app startup and providing
 * singleton access to the service instances.
 *
 * ─── MODULE 2 INTEGRATION POINT ───────────────────────────────────────────
 * Replace the stub implementations with real ones:
 *
 *   import {OnnxFaceRecognitionService} from './OnnxFaceRecognitionService';
 *   import {MediaPipeLivenessService}   from './MediaPipeLivenessService';
 *
 * Both files will be created in Module 2.
 * ──────────────────────────────────────────────────────────────────────────
 */

import type {IFaceRecognitionService} from './IFaceRecognitionService';
import type {ILivenessService} from './ILivenessService';
import {StubFaceRecognitionService} from './stubs/StubFaceRecognitionService';
import {StubLivenessService} from './stubs/StubLivenessService';

let faceService: IFaceRecognitionService | null = null;
let livenessService: ILivenessService | null = null;
let isInitialised = false;

export async function initModels(): Promise<void> {
  if (isInitialised) return;

  console.log('[ModelLoader] Initialising AI models…');

  /*
   * MODULE 2 SWAP:
   * Replace StubFaceRecognitionService with OnnxFaceRecognitionService
   * Replace StubLivenessService with MediaPipeLivenessService
   */
  faceService = new StubFaceRecognitionService();
  livenessService = new StubLivenessService();

  await Promise.all([
    faceService.loadModel(),
    livenessService.loadModel(),
  ]);

  isInitialised = true;
  console.log('[ModelLoader] All models ready.');
}

export function getFaceService(): IFaceRecognitionService {
  if (!faceService) throw new Error('[ModelLoader] Models not initialised.');
  return faceService;
}

export function getLivenessService(): ILivenessService {
  if (!livenessService) throw new Error('[ModelLoader] Models not initialised.');
  return livenessService;
}

export async function disposeModels(): Promise<void> {
  await faceService?.dispose();
  await livenessService?.dispose();
  faceService = null;
  livenessService = null;
  isInitialised = false;
}
