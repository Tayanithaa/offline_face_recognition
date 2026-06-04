import React, {useState, useCallback} from 'react';
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  StyleSheet,
  Alert,
  ActivityIndicator,
  ScrollView,
} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import type {NativeStackScreenProps} from '@react-navigation/native-stack';
import type {RootStackParamList} from '../types';
import CameraView from '../components/CameraView';
import {useRegistration} from '../hooks/useAuth';

type Props = NativeStackScreenProps<RootStackParamList, 'Registration'>;

type RegistrationStep = 'enter_name' | 'capture' | 'processing' | 'done';

export default function RegistrationScreen({
  navigation,
}: Props): React.JSX.Element {
  const [step, setStep] = useState<RegistrationStep>('enter_name');
  const [name, setName] = useState('');
  const [captureCount, setCaptureCount] = useState(0);

  const {register, isProcessing, statusMessage} = useRegistration();

  const TARGET_CAPTURES = 4;

  const handleNameConfirm = () => {
    const trimmed = name.trim();
    if (trimmed.length < 2) {
      Alert.alert('Name required', 'Please enter at least 2 characters.');
      return;
    }
    setStep('capture');
  };

  const handleFrameCapture = useCallback(
    async (frameBase64: string) => {
      if (isProcessing || captureCount >= TARGET_CAPTURES) return;

      const newCount = captureCount + 1;
      setCaptureCount(newCount);

      if (newCount >= TARGET_CAPTURES) {
        setStep('processing');
        const result = await register(name.trim(), frameBase64);
        if (result.success) {
          setStep('done');
        } else {
          Alert.alert('Registration Failed', result.error ?? 'Unknown error', [
            {
              text: 'Retry',
              onPress: () => {
                setCaptureCount(0);
                setStep('capture');
              },
            },
          ]);
        }
      }
    },
    [captureCount, isProcessing, name, register],
  );

  const handleDone = () => navigation.goBack();

  return (
    <SafeAreaView style={styles.container} edges={['bottom']}>
      <ScrollView
        contentContainerStyle={styles.scroll}
        keyboardShouldPersistTaps="handled">

        {/* ── Step 1: Name Entry ─────────────────────── */}
        {step === 'enter_name' && (
          <View style={styles.card}>
            <Text style={styles.cardTitle}>Who are you registering?</Text>
            <Text style={styles.cardDesc}>
              Enter a name for this biometric profile. It will be stored
              locally on-device only.
            </Text>
            <TextInput
              style={styles.input}
              placeholder="Full name or identifier"
              placeholderTextColor="#4A5568"
              value={name}
              onChangeText={setName}
              autoFocus
              returnKeyType="done"
              onSubmitEditing={handleNameConfirm}
            />
            <TouchableOpacity
              style={styles.primaryButton}
              onPress={handleNameConfirm}
              activeOpacity={0.85}>
              <Text style={styles.primaryButtonText}>Continue to Camera</Text>
            </TouchableOpacity>
          </View>
        )}

        {/* ── Step 2: Camera Capture ─────────────────── */}
        {step === 'capture' && (
          <View style={styles.cameraSection}>
            <Text style={styles.instructionText}>
              Look straight at the camera.{'\n'}Hold still while we capture
              your face.
            </Text>
            <Text style={styles.captureProgress}>
              Captures: {captureCount} / {TARGET_CAPTURES}
            </Text>

            {/* Progress bar */}
            <View style={styles.progressBar}>
              <View
                style={[
                  styles.progressFill,
                  {width: `${(captureCount / TARGET_CAPTURES) * 100}%`},
                ]}
              />
            </View>

            <CameraView
              mode="registration"
              onFrameCapture={handleFrameCapture}
              overlayMessage={`Registering: ${name}`}
            />

            <Text style={styles.hintText}>
              Keep your face centred in the frame.{'\n'}
              Good lighting improves accuracy.
            </Text>
          </View>
        )}

        {/* ── Step 3: Processing ─────────────────────── */}
        {step === 'processing' && (
          <View style={styles.statusCard}>
            <ActivityIndicator size="large" color="#4A9EFF" />
            <Text style={styles.statusTitle}>Registering…</Text>
            <Text style={styles.statusMessage}>
              {statusMessage || 'Generating face embeddings…'}
            </Text>
          </View>
        )}

        {/* ── Step 4: Done ───────────────────────────── */}
        {step === 'done' && (
          <View style={styles.statusCard}>
            <Text style={styles.successIcon}>✓</Text>
            <Text style={styles.statusTitle}>Registration Complete</Text>
            <Text style={styles.statusMessage}>
              {name} has been enrolled successfully.{'\n'}
              {TARGET_CAPTURES} face embeddings stored locally.
            </Text>
            <TouchableOpacity
              style={styles.primaryButton}
              onPress={handleDone}
              activeOpacity={0.85}>
              <Text style={styles.primaryButtonText}>Back to Home</Text>
            </TouchableOpacity>
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0F0F1A',
  },
  scroll: {
    flexGrow: 1,
    padding: 20,
  },
  card: {
    backgroundColor: '#1A1A2E',
    borderRadius: 16,
    padding: 22,
    marginTop: 20,
  },
  cardTitle: {
    color: '#E2E8F0',
    fontSize: 20,
    fontWeight: '700',
    marginBottom: 8,
  },
  cardDesc: {
    color: '#718096',
    fontSize: 14,
    lineHeight: 21,
    marginBottom: 22,
  },
  input: {
    backgroundColor: '#0F0F1A',
    borderWidth: 1,
    borderColor: '#2D3748',
    borderRadius: 10,
    padding: 14,
    color: '#E2E8F0',
    fontSize: 16,
    marginBottom: 18,
  },
  primaryButton: {
    backgroundColor: '#4A9EFF',
    borderRadius: 12,
    paddingVertical: 15,
    alignItems: 'center',
  },
  primaryButtonText: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '700',
  },
  cameraSection: {
    flex: 1,
    alignItems: 'center',
  },
  instructionText: {
    color: '#E2E8F0',
    fontSize: 16,
    textAlign: 'center',
    marginBottom: 16,
    lineHeight: 24,
  },
  captureProgress: {
    color: '#4A9EFF',
    fontSize: 14,
    fontWeight: '600',
    marginBottom: 8,
  },
  progressBar: {
    width: '100%',
    height: 4,
    backgroundColor: '#2D3748',
    borderRadius: 2,
    marginBottom: 20,
  },
  progressFill: {
    height: 4,
    backgroundColor: '#4A9EFF',
    borderRadius: 2,
  },
  hintText: {
    color: '#718096',
    fontSize: 13,
    textAlign: 'center',
    marginTop: 16,
    lineHeight: 20,
  },
  statusCard: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 20,
    gap: 16,
  },
  successIcon: {
    fontSize: 60,
    color: '#48BB78',
  },
  statusTitle: {
    color: '#E2E8F0',
    fontSize: 22,
    fontWeight: '700',
    textAlign: 'center',
  },
  statusMessage: {
    color: '#718096',
    fontSize: 15,
    textAlign: 'center',
    lineHeight: 23,
  },
});
