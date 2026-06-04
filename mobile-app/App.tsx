import React, {useEffect} from 'react';
import {StatusBar} from 'react-native';
import {SafeAreaProvider} from 'react-native-safe-area-context';
import AppNavigator from './src/navigation/AppNavigator';
import {initDatabase} from './src/db/database';
import {initModels} from './src/ai/ModelLoader';

export default function App(): React.JSX.Element {
  useEffect(() => {
    const bootstrap = async () => {
      try {
        await initDatabase();
        await initModels();
        console.log('[App] Bootstrap complete.');
      } catch (err) {
        console.error('[App] Bootstrap failed:', err);
      }
    };
    bootstrap();
  }, []);

  return (
    <SafeAreaProvider>
      <StatusBar barStyle="light-content" backgroundColor="#0F0F1A" />
      <AppNavigator />
    </SafeAreaProvider>
  );
}
