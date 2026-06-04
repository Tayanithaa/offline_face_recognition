import React from 'react';
import {NavigationContainer} from '@react-navigation/native';
import {createNativeStackNavigator} from '@react-navigation/native-stack';
import type {RootStackParamList} from '../types';
import HomeScreen from '../screens/HomeScreen';
import RegistrationScreen from '../screens/RegistrationScreen';
import VerificationScreen from '../screens/VerificationScreen';

const Stack = createNativeStackNavigator<RootStackParamList>();

export default function AppNavigator(): React.JSX.Element {
  return (
    <NavigationContainer>
      <Stack.Navigator
        initialRouteName="Home"
        screenOptions={{
          headerStyle: {backgroundColor: '#1A1A2E'},
          headerTintColor: '#E2E8F0',
          headerTitleStyle: {fontWeight: '700', fontSize: 18},
          headerBackTitleVisible: false,
          animation: 'slide_from_right',
        }}>
        <Stack.Screen
          name="Home"
          component={HomeScreen}
          options={{title: 'Secure Face Auth', headerShown: false}}
        />
        <Stack.Screen
          name="Registration"
          component={RegistrationScreen}
          options={{title: 'Register Face'}}
        />
        <Stack.Screen
          name="Verification"
          component={VerificationScreen}
          options={{title: 'Verify Identity'}}
        />
      </Stack.Navigator>
    </NavigationContainer>
  );
}
