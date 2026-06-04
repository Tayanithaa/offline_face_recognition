import React from 'react';
import {View, Text, StyleSheet} from 'react-native';
import type {LivenessState, LivenessStep} from '../types';

interface LivenessGuideProps {
  livenessState: LivenessState;
}

const STEP_LABELS: Record<LivenessStep, string> = {
  blink: 'Blink twice',
  turn_left: 'Turn head left',
  turn_right: 'Turn head right',
};

const STEP_ICONS: Record<LivenessStep, string> = {
  blink: '👁',
  turn_left: '⬅',
  turn_right: '➡',
};

const ALL_STEPS: LivenessStep[] = ['blink', 'turn_left', 'turn_right'];

export default function LivenessGuide({
  livenessState,
}: LivenessGuideProps): React.JSX.Element {
  const {stage, stepsCompleted, remainingSeconds, message} = livenessState;

  const isPassed = stage === 'passed';
  const isFailed = stage === 'failed' || stage === 'timeout';

  return (
    <View style={styles.container}>
      {/* Timer */}
      <View style={styles.timerRow}>
        <View
          style={[
            styles.timerBadge,
            remainingSeconds <= 5 && styles.timerBadgeUrgent,
          ]}>
          <Text
            style={[
              styles.timerText,
              remainingSeconds <= 5 && styles.timerTextUrgent,
            ]}>
            {remainingSeconds}s
          </Text>
        </View>
        <Text style={styles.timerLabel}>remaining</Text>
      </View>

      {/* Status message */}
      <View
        style={[
          styles.messageBanner,
          isPassed && styles.messageBannerSuccess,
          isFailed && styles.messageBannerFail,
        ]}>
        <Text
          style={[
            styles.messageText,
            isPassed && styles.messageTextSuccess,
            isFailed && styles.messageTextFail,
          ]}>
          {message}
        </Text>
      </View>

      {/* Step checklist */}
      <View style={styles.stepsRow}>
        {ALL_STEPS.map(step => {
          const done = stepsCompleted.includes(step);
          return (
            <View
              key={step}
              style={[styles.stepItem, done && styles.stepItemDone]}>
              <Text style={styles.stepIcon}>{STEP_ICONS[step]}</Text>
              <Text style={[styles.stepLabel, done && styles.stepLabelDone]}>
                {STEP_LABELS[step]}
              </Text>
              {done && <Text style={styles.checkMark}>✓</Text>}
            </View>
          );
        })}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    paddingHorizontal: 20,
    paddingTop: 16,
    paddingBottom: 12,
    gap: 12,
  },
  timerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  timerBadge: {
    backgroundColor: '#1A2744',
    borderRadius: 20,
    paddingHorizontal: 12,
    paddingVertical: 4,
    borderWidth: 1,
    borderColor: '#4A9EFF',
  },
  timerBadgeUrgent: {
    backgroundColor: '#3B1010',
    borderColor: '#FC8181',
  },
  timerText: {
    color: '#4A9EFF',
    fontSize: 14,
    fontWeight: '700',
  },
  timerTextUrgent: {
    color: '#FC8181',
  },
  timerLabel: {
    color: '#718096',
    fontSize: 13,
  },
  messageBanner: {
    backgroundColor: '#1A1A2E',
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 16,
    borderLeftWidth: 3,
    borderLeftColor: '#4A9EFF',
  },
  messageBannerSuccess: {
    borderLeftColor: '#48BB78',
    backgroundColor: '#0F2A1A',
  },
  messageBannerFail: {
    borderLeftColor: '#FC8181',
    backgroundColor: '#2A0F0F',
  },
  messageText: {
    color: '#E2E8F0',
    fontSize: 15,
    fontWeight: '600',
  },
  messageTextSuccess: {
    color: '#48BB78',
  },
  messageTextFail: {
    color: '#FC8181',
  },
  stepsRow: {
    flexDirection: 'row',
    gap: 8,
  },
  stepItem: {
    flex: 1,
    alignItems: 'center',
    backgroundColor: '#1A1A2E',
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 6,
    borderWidth: 1,
    borderColor: '#2D3748',
    gap: 4,
  },
  stepItemDone: {
    backgroundColor: '#0F2A1A',
    borderColor: '#48BB78',
  },
  stepIcon: {
    fontSize: 18,
  },
  stepLabel: {
    color: '#718096',
    fontSize: 11,
    textAlign: 'center',
  },
  stepLabelDone: {
    color: '#48BB78',
  },
  checkMark: {
    color: '#48BB78',
    fontSize: 13,
    fontWeight: '700',
  },
});
