# Windows Setup Guide — React Native CLI + Android

Complete step-by-step instructions to run SecureFaceAuth on a physical
Android device from a Windows machine.

---

## Part 1 — Install Prerequisites

### 1.1 Node.js

Download from: https://nodejs.org  
Install version **20 LTS** (includes npm).

Verify:
```
node --version   → v20.x.x
npm --version    → 10.x.x
```

---

### 1.2 JDK 17

React Native 0.73 requires **JDK 17** exactly.

Option A — From Android Studio (recommended, see 1.3)  
Option B — Standalone: https://adoptium.net  
Choose: **Temurin 17 (LTS)**, Windows x64 MSI installer.

After install, set environment variable:
```
JAVA_HOME = C:\Program Files\Eclipse Adoptium\jdk-17.x.x.x-hotspot
```
Add to PATH: `%JAVA_HOME%\bin`

Verify:
```
java --version   → openjdk 17
```

---

### 1.3 Android Studio

Download: https://developer.android.com/studio

During setup, ensure these are ticked:
- ✅ Android SDK
- ✅ Android SDK Platform
- ✅ Android Virtual Device

After first launch → **More Actions → SDK Manager**:

**SDK Platforms tab:**
- ✅ Android 14.0 (API 34)
- ✅ Android 13.0 (API 33)

**SDK Tools tab:**
- ✅ Android SDK Build-Tools 34
- ✅ Android SDK Command-line Tools (latest)
- ✅ Android Emulator
- ✅ Android SDK Platform-Tools
- ✅ NDK (Side by side) → version **25.1.8937393**

Click **Apply** and let everything download.

---

### 1.4 Environment Variables

Open: Control Panel → System → Advanced System Settings → Environment Variables

**System Variables — Add New:**

| Variable | Value |
|---|---|
| `ANDROID_HOME` | `C:\Users\<YourName>\AppData\Local\Android\Sdk` |
| `JAVA_HOME` | Path to JDK 17 (see 1.2) |

**System Variables — Edit Path, Add:**
```
%ANDROID_HOME%\platform-tools
%ANDROID_HOME%\tools
%ANDROID_HOME%\tools\bin
%ANDROID_HOME%\emulator
%JAVA_HOME%\bin
```

Verify (open a new cmd window):
```
adb --version          → Android Debug Bridge version ...
java --version         → openjdk 17
```

---

### 1.5 React Native CLI

```
npm install -g @react-native-community/cli
```

---

## Part 2 — Physical Android Device Setup

### 2.1 Enable Developer Options

On your Android phone:
1. Settings → About Phone
2. Tap **Build Number** 7 times
3. A message "You are now a developer!" appears

### 2.2 Enable USB Debugging

Settings → Developer Options:
- ✅ USB Debugging ON
- ✅ Stay Awake (optional but helpful)

### 2.3 Connect via USB

1. Connect phone to PC with USB cable
2. Phone will prompt: "Allow USB Debugging?" → tap **Allow**
3. Verify device is recognized:
```
adb devices
```
Expected output:
```
List of devices attached
XXXXXXXXXXXXXXXX    device
```
If it says `unauthorized`, disconnect and reconnect, accept the prompt again.

---

## Part 3 — Project Setup

### 3.1 Clone / extract the project

```
# Extract the project folder to, e.g.:
C:\Projects\SecureFaceAuth\mobile-app
```

### 3.2 Copy Phase 1 model files

From the project root, copy the models into `mobile-app\assets\models\`:

```
copy models\mobilefacenet.onnx   mobile-app\assets\models\mobilefacenet.onnx
copy models\face_landmarker.task mobile-app\assets\models\face_landmarker.task
```

### 3.3 Install dependencies

```
cd mobile-app
npm install
```

### 3.4 Grant execute permission on gradlew

In Git Bash or WSL:
```
chmod +x android/gradlew
```
Or on Windows cmd, skip this — `gradlew.bat` is used automatically.

---

## Part 4 — Generate Debug Keystore

The debug keystore signs the debug APK. Run this **once** inside `mobile-app\android\app\`:

```
cd android\app
keytool -genkey -v ^
  -keystore debug.keystore ^
  -storepass android ^
  -alias androiddebugkey ^
  -keypass android ^
  -dname "CN=Android Debug,O=Android,C=US" ^
  -keyalg RSA ^
  -keysize 2048 ^
  -validity 10000
```

`keytool` is found in `%JAVA_HOME%\bin`.

---

## Part 5 — Run the App

### 5.1 Start Metro bundler (keep this terminal open)

```
cd mobile-app
npx react-native start
```

Wait until you see:
```
BUNDLE  ./index.js
```

### 5.2 Run on device (new terminal)

```
cd mobile-app
npx react-native run-android
```

This will:
1. Compile the Android APK (first run takes 3–5 minutes)
2. Install the APK on your connected device
3. Launch the app automatically

Expected output:
```
BUILD SUCCESSFUL in 2m 30s
info Installing the app...
info Launching the app on the device...
```

---

## Part 6 — Troubleshooting

### "SDK location not found"
Create `mobile-app\android\local.properties`:
```
sdk.dir=C:\\Users\\<YourName>\\AppData\\Local\\Android\\Sdk
```

### "No connected devices"
```
adb kill-server
adb start-server
adb devices
```

### "Gradle build failed — could not find NDK"
In Android Studio → SDK Manager → SDK Tools → NDK (Side by side)  
Install version `25.1.8937393` exactly.

### "Could not find com.facebook.react:react-android"
This means `node_modules` didn't install correctly:
```
cd mobile-app
rmdir /s /q node_modules
npm install
```

### Metro bundler port conflict
```
npx react-native start --port 8082
```
And in a separate terminal:
```
npx react-native run-android --port 8082
```

### "App crashes on launch"
```
adb logcat *:E
```
Look for `com.securefaceauth` in the output.

---

## Part 7 — Verify it Works

After successful install, the app should show:
- **Home Screen** with dark blue background
- "Secure Face Auth" title
- "Register New Face" and "Verify Identity" buttons
- "Registered Users (0)" section

✅ Module 1 (skeleton) is confirmed running.  
⬜ Module 2 (AI inference) will enable real face recognition.

---

## Quick Reference

| Command | Purpose |
|---|---|
| `adb devices` | Check connected devices |
| `npx react-native start` | Start Metro bundler |
| `npx react-native run-android` | Build + install + launch |
| `npx react-native start --reset-cache` | Clear Metro cache |
| `adb logcat \*:E` | View device error logs |
| `cd android && gradlew clean` | Clean Android build |
