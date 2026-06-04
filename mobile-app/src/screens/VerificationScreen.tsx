import React, {useState} from 'react';
import {
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import type {NativeStackScreenProps} from '@react-navigation/native-stack';
import type {AuthOutcome, RootStackParamList} from '../types';
import CameraView from '../components/CameraView';
import LivenessGuide from '../components/LivenessGuide';
import AuthResultBanner from '../components/AuthResultBanner';
import {useVerification} from '../hooks/useAuth';

type Props = NativeStackScreenProps<RootStackParamList, 'Verification'>;

type VerificationStep = 'liveness' | 'matching' | 'result';

export default function VerificationScreen({
  navigation,
}: Props): React.JSX.Element {
  const [step, setStep] = useState<VerificationStep>('liveness');
  const [outcome, setOutcome] = useState<AuthOutcome | null>(null);

  const {livenessState, verify, isProcessing} = useVerification();

  const handleLivenessPassed = async (capturedFrameBase64: string) => {
    setStep('matching');
    const result = await verify(capturedFrameBase64);
    setOutcome(result);
    setStep('result');
  };

  const handleRetry = () => {
    setOutcome(null);
    setStep('liveness');
  };

  return (
    <SafeAreaView style={styles.container} edges={['bottom']}>

      {/* ── Liveness Challenge ──────────────────────── */}
      {step === 'liveness' && (
        <View style={styles.flex}>
          <LivenessGuide livenessState={livenessState} />
          <CameraView
            mode="verification"
            onLivenessPassed={handleLivenessPassed}
            overlayMessage={livenessState.message}
          />
        </View>
      )}

      {/* ── Matching ───────────────────────────────── */}
      {step === 'matching' && (
        <View style={styles.centred}>
          <ActivityIndicator size="large" color="#4A9EFF" />
          <Text style={styles.matchingText}>Matching face…</Text>
          <Text style={styles.matchingSubText}>
            Running cosine similarity against stored embeddings
          </Text>
        </View>
      )}

      {/* ── Result ─────────────────────────────────── */}
      {step === 'result' && outcome && (
        <View style={styles.resultContainer}>
          <AuthResultBanner outcome={outcome} />

          <View style={styles.resultActions}>
            <TouchableOpacity
              style={styles.retryButton}
              onPress={handleRetry}
              activeOpacity={0.85}>
              <Text style={styles.retryButtonText}>Try Again</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.homeButton}
              onPress={() => navigation.goBack()}
              activeOpacity={0.85}>
              <Text style={styles.homeButtonText}>Home</Text>
            </TouchableOpacity>
          </View>
        </View>
      )}

      {isProcessing && step !== 'matching' && (
        <View style={styles.processingOverlay}>
          <ActivityIndicator size="large" color="#FFFFFF" />
        </View>
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0F0F1A',
  },
  flex: {
    flex: 1,
  },
  centred: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 14,
    paddingHorizontal: 32,
  },
  matchingText: {
    color: '#E2E8F0',
    fontSize: 20,
    fontWeight: '700',
  },
  matchingSubText: {
    color: '#718096',
    fontSize: 13,
    textAlign: 'center',
    lineHeight: 20,
  },
  resultContainer: {
    flex: 1,
    padding: 20,
    justifyContent: 'space-between',
  },
  resultActions: {
    gap: 12,
    paddingBottom: 10,
  },
  retryButton: {
    backgroundColor: '#4A9EFF',
    borderRadius: 12,
    paddingVertical: 15,
    alignItems: 'center',
  },
  retryButtonText: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '700',
  },
  homeButton: {
    backgroundColor: '#1A1A2E',
    borderRadius: 12,
    paddingVertical: 15,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#2D3748',
  },
  homeButtonText: {
    color: '#718096',
    fontSize: 16,
    fontWeight: '600',
  },
  processingOverlay: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: '#00000066',
    justifyContent: 'center',
    alignItems: 'center',
  },
});
