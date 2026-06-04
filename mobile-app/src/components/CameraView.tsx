import React, {useCallback, useEffect, useRef, useState} from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  Platform,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
} from 'react-native-vision-camera';
import type {LivenessStage} from '../types';

// ─── Props ────────────────────────────────────────────────────────────────────

interface CameraViewProps {
  mode: 'registration' | 'verification';
  overlayMessage?: string;
  /**
   * Called by registration mode with a base64-encoded JPEG frame.
   * Module 2 will wire this to the frame processor.
   */
  onFrameCapture?: (frameBase64: string) => void;
  /**
   * Called by verification mode when liveness challenge is passed.
   * Carries the captured frame for face matching.
   */
  onLivenessPassed?: (frameBase64: string) => void;
}

// ─── Component ────────────────────────────────────────────────────────────────

export default function CameraView({
  mode,
  overlayMessage,
  onFrameCapture,
  onLivenessPassed,
}: CameraViewProps): React.JSX.Element {
  const {hasPermission, requestPermission} = useCameraPermission();
  const device = useCameraDevice('front');
  const camera = useRef<Camera>(null);

  const [permissionDenied, setPermissionDenied] = useState(false);
  const [isCameraReady, setIsCameraReady] = useState(false);

  // ── Permission handling ───────────────────────────────────────────────────
  useEffect(() => {
    if (!hasPermission) {
      requestPermission().then(granted => {
        if (!granted) setPermissionDenied(true);
      });
    }
  }, [hasPermission, requestPermission]);

  // ── Manual capture (registration) ────────────────────────────────────────
  const captureFrame = useCallback(async () => {
    if (!camera.current || !isCameraReady) return;

    try {
      const photo = await camera.current.takePhoto({
        qualityPrioritization: 'speed',
        enableShutterSound: false,
      });

      /*
       * MODULE 2 INTEGRATION POINT
       * ─────────────────────────────────────────────────────────────────────
       * Replace this stub with real frame processing:
       *
       *   const processed = await imagePreprocessor.cropAndResize(photo.path);
       *   const tensor = await imagePreprocessor.toModelTensor(processed);
       *   onFrameCapture?.(tensor);
       *
       * For now we pass the raw file path as placeholder.
       */
      onFrameCapture?.(photo.path);
    } catch (err) {
      console.error('[CameraView] Capture error:', err);
    }
  }, [isCameraReady, onFrameCapture]);

  // ── Auto-capture for registration (every 800 ms) ──────────────────────────
  const captureIntervalRef = useRef<ReturnType<typeof setInterval> | null>(
    null,
  );

  useEffect(() => {
    if (mode === 'registration' && isCameraReady) {
      captureIntervalRef.current = setInterval(captureFrame, 800);
    }
    return () => {
      if (captureIntervalRef.current) {
        clearInterval(captureIntervalRef.current);
      }
    };
  }, [mode, isCameraReady, captureFrame]);

  // ── Verification frame loop ───────────────────────────────────────────────
  /*
   * MODULE 2 INTEGRATION POINT
   * ─────────────────────────────────────────────────────────────────────────
   * In Module 2, attach a VisionCamera Frame Processor plugin here:
   *
   *   const frameProcessor = useFrameProcessor((frame) => {
   *     'worklet';
   *     const landmarks = runMediaPipe(frame);   // Native plugin
   *     const analysis  = analyseLiveness(landmarks);
   *     if (analysis.livenessStage === 'passed') {
   *       runOnJS(onLivenessPassed)(frame.toBase64());
   *     }
   *   }, []);
   *
   * The hook useLiveness (hooks/useLiveness.ts) holds the state machine
   * that the frame processor will drive.
   */

  // ─── Render ──────────────────────────────────────────────────────────────

  if (permissionDenied) {
    return (
      <View style={styles.placeholder}>
        <Text style={styles.placeholderIcon}>🔒</Text>
        <Text style={styles.placeholderText}>Camera permission denied</Text>
        <Text style={styles.placeholderSub}>
          Enable camera access in device Settings to use this feature.
        </Text>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.placeholder}>
        <Text style={styles.placeholderIcon}>📷</Text>
        <Text style={styles.placeholderText}>No front camera found</Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      {/* Live camera preview */}
      <Camera
        ref={camera}
        style={styles.camera}
        device={device}
        isActive={true}
        photo={true}
        onInitialized={() => setIsCameraReady(true)}
      />

      {/* Face guide oval */}
      <View style={styles.overlay} pointerEvents="none">
        <View style={styles.faceOval} />
        {overlayMessage && (
          <View style={styles.messageBox}>
            <Text style={styles.messageText}>{overlayMessage}</Text>
          </View>
        )}
      </View>

      {/* Manual capture button (verification only) */}
      {mode === 'verification' && (
        <TouchableOpacity
          style={styles.captureButton}
          onPress={() => {
            camera.current?.takePhoto({qualityPrioritization: 'speed'}).then(
              photo => onLivenessPassed?.(photo.path),
            );
          }}>
          <View style={styles.captureButtonInner} />
        </TouchableOpacity>
      )}

      {/* MODULE 2 placeholder watermark */}
      <View style={styles.m2Badge}>
        <Text style={styles.m2BadgeText}>Module 2: AI Inference</Text>
      </View>
    </View>
  );
}

// ─── Styles ───────────────────────────────────────────────────────────────────

const styles = StyleSheet.create({
  container: {
    width: '100%',
    aspectRatio: 3 / 4,
    borderRadius: 20,
    overflow: 'hidden',
    backgroundColor: '#0A0A14',
  },
  camera: {
    ...StyleSheet.absoluteFillObject,
  },
  overlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'center',
    alignItems: 'center',
  },
  faceOval: {
    width: '65%',
    aspectRatio: 3 / 4,
    borderRadius: 200,
    borderWidth: 2,
    borderColor: '#4A9EFF88',
    backgroundColor: 'transparent',
  },
  messageBox: {
    position: 'absolute',
    bottom: 24,
    left: 16,
    right: 16,
    backgroundColor: '#00000099',
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 14,
  },
  messageText: {
    color: '#E2E8F0',
    fontSize: 14,
    textAlign: 'center',
    fontWeight: '600',
  },
  captureButton: {
    position: 'absolute',
    bottom: 24,
    alignSelf: 'center',
    width: 68,
    height: 68,
    borderRadius: 34,
    borderWidth: 3,
    borderColor: '#FFFFFF',
    justifyContent: 'center',
    alignItems: 'center',
  },
  captureButtonInner: {
    width: 52,
    height: 52,
    borderRadius: 26,
    backgroundColor: '#FFFFFF',
  },
  m2Badge: {
    position: 'absolute',
    top: 10,
    right: 10,
    backgroundColor: '#FF6B6B33',
    borderRadius: 6,
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderWidth: 1,
    borderColor: '#FF6B6B55',
  },
  m2BadgeText: {
    color: '#FF6B6B',
    fontSize: 10,
    fontWeight: '600',
  },
  placeholder: {
    width: '100%',
    aspectRatio: 3 / 4,
    borderRadius: 20,
    backgroundColor: '#1A1A2E',
    justifyContent: 'center',
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#2D3748',
    padding: 24,
  },
  placeholderIcon: {
    fontSize: 48,
    marginBottom: 12,
  },
  placeholderText: {
    color: '#E2E8F0',
    fontSize: 16,
    fontWeight: '600',
    textAlign: 'center',
  },
  placeholderSub: {
    color: '#718096',
    fontSize: 13,
    textAlign: 'center',
    marginTop: 8,
    lineHeight: 20,
  },
});
