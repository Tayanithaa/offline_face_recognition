import React, {useCallback, useEffect, useState} from 'react';
import {
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  FlatList,
} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import type {NativeStackScreenProps} from '@react-navigation/native-stack';
import type {RootStackParamList, User} from '../types';
import {userRepository} from '../db/userRepository';

type Props = NativeStackScreenProps<RootStackParamList, 'Home'>;

export default function HomeScreen({navigation}: Props): React.JSX.Element {
  const [users, setUsers] = useState<User[]>([]);
  const [loading, setLoading] = useState(true);

  const loadUsers = useCallback(async () => {
    try {
      const all = await userRepository.getAll();
      setUsers(all);
    } catch (err) {
      console.error('[HomeScreen] Failed to load users:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const unsubscribe = navigation.addListener('focus', loadUsers);
    return unsubscribe;
  }, [navigation, loadUsers]);

  return (
    <SafeAreaView style={styles.container}>
      {/* Header */}
      <View style={styles.header}>
        <Text style={styles.title}>Secure Face Auth</Text>
        <Text style={styles.subtitle}>
          Offline biometric authentication
        </Text>
        <View style={styles.offlineBadge}>
          <View style={styles.offlineDot} />
          <Text style={styles.offlineText}>100% Offline</Text>
        </View>
      </View>

      {/* Action Buttons */}
      <View style={styles.actions}>
        <TouchableOpacity
          style={[styles.button, styles.buttonPrimary]}
          onPress={() => navigation.navigate('Registration')}
          activeOpacity={0.85}>
          <Text style={styles.buttonTextPrimary}>Register New Face</Text>
          <Text style={styles.buttonSub}>Enrol a user for the first time</Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.button, styles.buttonSecondary]}
          onPress={() => navigation.navigate('Verification')}
          activeOpacity={0.85}>
          <Text style={styles.buttonTextSecondary}>Verify Identity</Text>
          <Text style={[styles.buttonSub, {color: '#4A9EFF'}]}>
            Run liveness check + face match
          </Text>
        </TouchableOpacity>
      </View>

      {/* Registered Users */}
      <View style={styles.usersSection}>
        <Text style={styles.sectionTitle}>
          Registered Users ({users.length})
        </Text>
        {loading ? (
          <ActivityIndicator color="#4A9EFF" style={{marginTop: 16}} />
        ) : users.length === 0 ? (
          <Text style={styles.emptyText}>
            No users registered yet. Start by registering a face.
          </Text>
        ) : (
          <FlatList
            data={users}
            keyExtractor={item => item.id}
            renderItem={({item}) => (
              <View style={styles.userRow}>
                <View style={styles.userAvatar}>
                  <Text style={styles.userAvatarText}>
                    {item.name.charAt(0).toUpperCase()}
                  </Text>
                </View>
                <View>
                  <Text style={styles.userName}>{item.name}</Text>
                  <Text style={styles.userDate}>
                    Registered{' '}
                    {new Date(item.createdAt).toLocaleDateString()}
                  </Text>
                </View>
              </View>
            )}
          />
        )}
      </View>

      {/* Footer */}
      <Text style={styles.footer}>
        MobileFaceNet · MediaPipe · ONNX Runtime
      </Text>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0F0F1A',
    paddingHorizontal: 20,
  },
  header: {
    alignItems: 'center',
    paddingTop: 40,
    paddingBottom: 32,
  },
  title: {
    fontSize: 30,
    fontWeight: '800',
    color: '#E2E8F0',
    letterSpacing: 0.5,
  },
  subtitle: {
    fontSize: 14,
    color: '#718096',
    marginTop: 6,
  },
  offlineBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#1A2744',
    borderRadius: 20,
    paddingHorizontal: 12,
    paddingVertical: 5,
    marginTop: 14,
  },
  offlineDot: {
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: '#48BB78',
    marginRight: 6,
  },
  offlineText: {
    color: '#48BB78',
    fontSize: 12,
    fontWeight: '600',
  },
  actions: {
    gap: 12,
    marginBottom: 32,
  },
  button: {
    borderRadius: 14,
    paddingVertical: 18,
    paddingHorizontal: 22,
  },
  buttonPrimary: {
    backgroundColor: '#4A9EFF',
  },
  buttonSecondary: {
    backgroundColor: '#1A1A2E',
    borderWidth: 1,
    borderColor: '#4A9EFF',
  },
  buttonTextPrimary: {
    color: '#FFFFFF',
    fontSize: 17,
    fontWeight: '700',
  },
  buttonTextSecondary: {
    color: '#4A9EFF',
    fontSize: 17,
    fontWeight: '700',
  },
  buttonSub: {
    color: '#E2E8F0',
    fontSize: 12,
    marginTop: 3,
    opacity: 0.75,
  },
  usersSection: {
    flex: 1,
  },
  sectionTitle: {
    color: '#718096',
    fontSize: 13,
    fontWeight: '600',
    textTransform: 'uppercase',
    letterSpacing: 1,
    marginBottom: 12,
  },
  emptyText: {
    color: '#4A5568',
    fontSize: 14,
    textAlign: 'center',
    marginTop: 20,
    lineHeight: 22,
  },
  userRow: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#1A1A2E',
    borderRadius: 12,
    padding: 14,
    marginBottom: 8,
  },
  userAvatar: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: '#4A9EFF22',
    borderWidth: 1,
    borderColor: '#4A9EFF',
    justifyContent: 'center',
    alignItems: 'center',
    marginRight: 14,
  },
  userAvatarText: {
    color: '#4A9EFF',
    fontSize: 18,
    fontWeight: '700',
  },
  userName: {
    color: '#E2E8F0',
    fontSize: 15,
    fontWeight: '600',
  },
  userDate: {
    color: '#718096',
    fontSize: 12,
    marginTop: 2,
  },
  footer: {
    color: '#2D3748',
    fontSize: 11,
    textAlign: 'center',
    paddingBottom: 12,
  },
});
