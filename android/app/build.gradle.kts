plugins {
    id("com.android.application")
    id("kotlin-android")
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "work.nextline.translation_lab_v2"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = "27.0.12077973"

    packaging {
        jniLibs {
            // Required so Hexagon DSP Skel/Stub .so files exist on disk under nativeLibraryDir for ADSP_LIBRARY_PATH.
            useLegacyPackaging = true
            // Avoid duplicate libc++_shared.so conflicts with flutter_onnxruntime / NDK dependencies.
            pickFirsts.add("lib/arm64-v8a/libc++_shared.so")
        }
    }

    androidResources {
        noCompress += "gguf"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }

    kotlinOptions {
        jvmTarget = JavaVersion.VERSION_11.toString()
    }

    defaultConfig {
        applicationId = "work.nextline.translation_lab_v2"
        minSdk = 24
        targetSdk = flutter.targetSdkVersion
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    buildTypes {
        release {
            signingConfig = signingConfigs.getByName("debug")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
}

flutter {
    source = "../.."
}
