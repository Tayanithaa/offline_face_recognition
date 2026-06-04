/**
 * react-native-get-random-values must be imported before uuid.
 * This polyfills crypto.getRandomValues() on the RN runtime.
 */
import 'react-native-get-random-values';
import {AppRegistry} from 'react-native';
import App from './App';
import {name as appName} from './app.json';

AppRegistry.registerComponent(appName, () => App);
