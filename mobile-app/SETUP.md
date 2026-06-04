# Module 1 — Setup Guide

## Prerequisites

| Tool | Version |
|---|---|
| Node.js | ≥ 18 |
| Java JDK | 17 (Android) |
| Android Studio | Hedgehog or newer |
| Android SDK | API 33+ |
| React Native CLI | latest |

---

## 1. Install dependencies

```bash
cd mobile-app
npm install
```

---

## 2. Copy Phase 1 model files

The two model files must be copied from `models/` into `mobile-app/assets/models/`:

```bash
cp ../models/mobilefacenet.onnx  assets/models/mobilefacenet.onnx
cp ../models/face_landmarker.task assets/models/face_landmarker.task
```

These files are bundled with the Android APK at build time via Metro.

---

## 3. Android setup

### 3a. Camera permission

Add to `android/app/src/main/AndroidManifest.xml`:
```xml
<uses-permission android:name="android.permission.CAMERA" />
```

### 3b. Vision Camera plugin

In `android/app/build.gradle`:
```gradle
dependencies {
    implementation project(':react-native-vision-camera')
}
```

### 3c. Link native modules (auto-link)
```bash
npx react-native run-android
```

---

## 4. Start Metro bundler

```bash
npx react-native start
```

---

## 5. Run on device/emulator

```bash
npx react-native run-android
```

Minimum Android API: 26 (Android 8.0)

---

## 6. Verify Module 1 works

- [ ] App launches to Home Screen
- [ ] Tap "Register New Face" → Registration Screen opens
- [ ] Enter a name → camera opens
- [ ] After 4 captures → stub "Registration Complete" shows
- [ ] Tap "Verify Identity" → Verification Screen opens
- [ ] Liveness guide shows 3 steps (all stub, no AI yet)
- [ ] After tapping capture → stub result card appears

---

## Module 2 Integration Points

Every place that needs a real AI implementation is marked with:
```
// MODULE 2 INTEGRATION POINT
```

Files to implement in Module 2:

| File | What to implement |
|---|---|
| `src/ai/stubs/StubFaceRecognitionService.ts` | Replace with `OnnxFaceRecognitionService.ts` using `onnxruntime-react-native` |
| `src/ai/stubs/StubLivenessService.ts` | Replace with `MediaPipeLivenessService.ts` using MediaPipe WASM via WebView bridge |
| `src/utils/imagePreprocessor.ts` | Implement `toModelTensor()` using `expo-image-manipulator` |
| `src/ai/ModelLoader.ts` | Swap stub imports for real service imports |
| `src/components/CameraView.tsx` | Attach Vision Camera frame processor, feed frames to liveness hook |

---

## Architecture overview

```
App.tsx
  └── initDatabase()          ← SQLite WAL schema created here
  └── AppNavigator
        ├── HomeScreen         ← Lists registered users from SQLite
        ├── RegistrationScreen ← 4-frame capture + stub embedding + SQLite write
        └── VerificationScreen ← Liveness guide + stub matching + result banner

AI layer (stubs in Module 1, real in Module 2):
  ModelLoader.ts
    ├── StubFaceRecognitionService   → OnnxFaceRecognitionService (Module 2)
    └── StubLivenessService          → MediaPipeLivenessService   (Module 2)

Database layer (fully real, not stubbed):
  database.ts            ← schema init
  userRepository.ts      ← CRUD users
  embeddingRepository.ts ← CRUD embeddings (Float32 BLOBs)
  authLogRepository.ts   ← audit log with synced flag for Phase 3 AWS
```
