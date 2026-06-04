const {getDefaultConfig, mergeConfig} = require('@react-native/metro-config');

/**
 * Metro configuration
 * https://reactnative.dev/docs/metro
 *
 * Assets: .onnx and .task model files are registered as asset extensions
 * so Metro bundles them alongside the JS code for on-device inference.
 */
const defaultConfig = getDefaultConfig(__dirname);

const config = {
  resolver: {
    assetExts: [
      ...defaultConfig.resolver.assetExts,
      'onnx',   // MobileFaceNet model
      'task',   // MediaPipe FaceLandmarker model
      'bin',
      'db',
    ],
  },
};

module.exports = mergeConfig(defaultConfig, config);
