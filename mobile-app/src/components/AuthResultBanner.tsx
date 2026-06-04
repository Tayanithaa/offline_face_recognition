import React from 'react';
import {View, Text, StyleSheet} from 'react-native';
import type {AuthOutcome} from '../types';

interface AuthResultBannerProps {
  outcome: AuthOutcome;
}

export default function AuthResultBanner({
  outcome,
}: AuthResultBannerProps): React.JSX.Element {
  const {result, matchedUser, confidence, threshold, livenessPass, timestamp} =
    outcome;

  const isSuccess = result === 'success';
  const isLivenessFail = result === 'liveness_fail';

  return (
    <View style={styles.container}>
      {/* Main result */}
      <View
        style={[
          styles.resultCard,
          isSuccess ? styles.resultSuccess : styles.resultFail,
        ]}>
        <Text style={styles.resultIcon}>
          {isSuccess ? '✓' : isLivenessFail ? '⚠' : '✗'}
        </Text>
        <Text
          style={[
            styles.resultTitle,
            isSuccess ? styles.textSuccess : styles.textFail,
          ]}>
          {isSuccess
            ? 'Identity Verified'
            : isLivenessFail
            ? 'Liveness Check Failed'
            : 'Authentication Failed'}
        </Text>
        {isSuccess && matchedUser && (
          <Text style={styles.matchedName}>{matchedUser.name}</Text>
        )}
        {isLivenessFail && (
          <Text style={styles.failReason}>
            Anti-spoofing check did not pass.{'\n'}Please try again in good
            lighting.
          </Text>
        )}
        {result === 'failure' && (
          <Text style={styles.failReason}>
            No matching face found in the database.
          </Text>
        )}
      </View>

      {/* Details row */}
      {result !== 'liveness_fail' && (
        <View style={styles.detailsCard}>
          <DetailRow
            label="Confidence"
            value={
              confidence != null ? `${(confidence * 100).toFixed(1)}%` : '—'
            }
            highlight={isSuccess}
          />
          <View style={styles.divider} />
          <DetailRow
            label="Threshold"
            value={`${(threshold * 100).toFixed(0)}%`}
          />
          <View style={styles.divider} />
          <DetailRow
            label="Liveness"
            value={livenessPass ? 'Passed' : 'Failed'}
            highlight={livenessPass}
            negative={!livenessPass}
          />
          <View style={styles.divider} />
          <DetailRow
            label="Timestamp"
            value={new Date(timestamp).toLocaleTimeString()}
          />
        </View>
      )}
    </View>
  );
}

function DetailRow({
  label,
  value,
  highlight = false,
  negative = false,
}: {
  label: string;
  value: string;
  highlight?: boolean;
  negative?: boolean;
}) {
  return (
    <View style={styles.detailRow}>
      <Text style={styles.detailLabel}>{label}</Text>
      <Text
        style={[
          styles.detailValue,
          highlight && styles.textSuccess,
          negative && styles.textFail,
        ]}>
        {value}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    gap: 16,
    paddingTop: 20,
  },
  resultCard: {
    borderRadius: 20,
    padding: 32,
    alignItems: 'center',
    gap: 8,
  },
  resultSuccess: {
    backgroundColor: '#0A2A18',
    borderWidth: 1,
    borderColor: '#48BB78',
  },
  resultFail: {
    backgroundColor: '#2A0A0A',
    borderWidth: 1,
    borderColor: '#FC8181',
  },
  resultIcon: {
    fontSize: 56,
    marginBottom: 4,
  },
  resultTitle: {
    fontSize: 22,
    fontWeight: '800',
    textAlign: 'center',
  },
  textSuccess: {
    color: '#48BB78',
  },
  textFail: {
    color: '#FC8181',
  },
  matchedName: {
    color: '#E2E8F0',
    fontSize: 26,
    fontWeight: '700',
    marginTop: 6,
  },
  failReason: {
    color: '#718096',
    fontSize: 13,
    textAlign: 'center',
    lineHeight: 20,
    marginTop: 4,
  },
  detailsCard: {
    backgroundColor: '#1A1A2E',
    borderRadius: 14,
    paddingVertical: 4,
    paddingHorizontal: 16,
  },
  detailRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 13,
  },
  divider: {
    height: 1,
    backgroundColor: '#2D3748',
  },
  detailLabel: {
    color: '#718096',
    fontSize: 14,
  },
  detailValue: {
    color: '#E2E8F0',
    fontSize: 14,
    fontWeight: '600',
  },
});
