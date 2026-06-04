/**
 * idUtils — UUID generation for React Native CLI
 *
 * react-native-get-random-values must be imported at the app entry point
 * (index.js) before uuid is used anywhere.
 */
import {v4 as uuidv4} from 'uuid';

export function generateId(): string {
  return uuidv4();
}
