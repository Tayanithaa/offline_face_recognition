import {useState, useCallback} from 'react';
import type {AuthOutcome} from '../types';
import {getFaceService} from '../ai/ModelLoader';
import {FaceMatcher} from '../ai/FaceMatcher';
import {embeddingRepository} from '../db/embeddingRepository';
import {userRepository} from '../db/userRepository';
import {toModelTensor} from '../utils/imagePreprocessor';
import {generateId} from '../utils/idUtils';
import {useLiveness} from './useLiveness';

// ─── useRegistration ──────────────────────────────────────────────────────────

interface RegistrationResult {
  success: boolean;
  error?: string;
}

/**
 * useRegistration
 *
 * Orchestrates the full registration flow:
 *   Camera frame → ImagePreprocessor → MobileFaceNet → SQLite
 *
 * Module 2 wires the real ONNX service into getFaceService().
 */
export function useRegistration() {
  const [isProcessing, setIsProcessing] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');

  const register = useCallback(
    async (
      userName: string,
      frameBase64: string,
    ): Promise<RegistrationResult> => {
      setIsProcessing(true);
      try {
        setStatusMessage('Preprocessing frame…');
        const processedFrame = await toModelTensor(frameBase64);

        setStatusMessage('Generating face embedding…');
        const faceService = getFaceService();
        const embeddingResult = await faceService.generateEmbedding(processedFrame);

        if (!embeddingResult.success || !embeddingResult.embedding) {
          return {success: false, error: embeddingResult.error ?? 'No face detected'};
        }

        setStatusMessage('Saving to local database…');
        const userId = generateId();
        const now = Date.now();

        await userRepository.insert({
          id: userId,
          name: userName,
          createdAt: now,
          updatedAt: now,
        });

        await embeddingRepository.insert({
          id: generateId(),
          userId,
          embedding: embeddingResult.embedding,
          capturedAt: now,
        });

        setStatusMessage('Registration complete.');
        return {success: true};
      } catch (err: any) {
        console.error('[useRegistration] Error:', err);
        return {success: false, error: err?.message ?? 'Unexpected error'};
      } finally {
        setIsProcessing(false);
      }
    },
    [],
  );

  return {register, isProcessing, statusMessage};
}

// ─── useVerification ──────────────────────────────────────────────────────────

/**
 * useVerification
 *
 * Orchestrates the full verification flow:
 *   Liveness challenge → Camera frame → MobileFaceNet → Cosine match → Result
 *
 * Module 2 wires real MediaPipe liveness signals into the useLiveness() hook.
 */
export function useVerification() {
  const [isProcessing, setIsProcessing] = useState(false);
  const {livenessState, processFrame, reset: resetLiveness} = useLiveness();

  const matcher = new FaceMatcher();

  const verify = useCallback(
    async (capturedFrameBase64: string): Promise<AuthOutcome> => {
      setIsProcessing(true);
      try {
        const livenessPass = livenessState.stage === 'passed';

        if (!livenessPass) {
          return {
            result: 'liveness_fail',
            threshold: 0.6,
            livenessPass: false,
            timestamp: Date.now(),
          };
        }

        // Generate embedding for the captured frame
        const processedFrame = await toModelTensor(capturedFrameBase64);
        const faceService = getFaceService();
        const embeddingResult = await faceService.generateEmbedding(processedFrame);

        if (!embeddingResult.success || !embeddingResult.embedding) {
          return {
            result: 'failure',
            confidence: 0,
            threshold: 0.6,
            livenessPass: true,
            timestamp: Date.now(),
          };
        }

        // Load all stored embeddings and run cosine match
        const storedEmbeddings = await embeddingRepository.getAll();
        const outcome = await matcher.match(
          embeddingResult.embedding,
          storedEmbeddings,
          true,
        );

        return outcome;
      } catch (err: any) {
        console.error('[useVerification] Error:', err);
        return {
          result: 'failure',
          confidence: 0,
          threshold: 0.6,
          livenessPass: livenessState.stage === 'passed',
          timestamp: Date.now(),
        };
      } finally {
        setIsProcessing(false);
      }
    },
    [livenessState.stage, matcher],
  );

  return {livenessState, processFrame, verify, isProcessing, resetLiveness};
}
