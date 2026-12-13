plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.chaquo.python")
}

// -PwithPdf=false : sans lecture des PDF si une des bibliotheques PDF n'est pas disponible pour Android (images et MusicXML restent lus)
val withPdf = (project.findProperty("withPdf") ?: "true") == "true"

android {
    namespace = "fr.accordeonscan"
    compileSdk = 35
    defaultConfig {
        applicationId = "fr.accordeonscan"
        minSdk = 26
        targetSdk = 35
        versionCode = 3
        versionName = "3.0"
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") }     // telephones recents + emulateur
    }
    buildFeatures { compose = true }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
}

chaquopy {
    defaultConfig {
        // 3.10 : c'est la seule version recente de Python pour laquelle Chaquopy fournit OpenCV (opencv-python-headless 4.5.1.48)
        version = "3.10"
        pip {
            // music21 declare matplotlib (graphiques) dont on n'a pas besoin. Chaquopy n'accepte pas "--no-deps" sur une seule ligne :
            // on l'applique a tout (options) et on liste donc soi-meme TOUTES les dependances ci-dessous.
            options("--no-deps")
            // music21 et ses dependances (sans matplotlib)
            install("music21")
            install("numpy"); install("chardet"); install("joblib"); install("cloudpickle"); install("jsonpickle")
            install("more-itertools"); install("webcolors"); install("defusedxml")
            install("requests"); install("certifi"); install("charset-normalizer"); install("idna"); install("urllib3")
            // homr (lecture optique, moteur d'Andromr) : traitement d'image + generation MusicXML
            install("opencv-python-headless"); install("pillow"); install("musicxml"); install("verysimpletree"); install("typing_extensions")
            if (withPdf) {
                install("pypdf"); install("pypdfium2")
                install("pdfplumber"); install("pdfminer.six"); install("cryptography"); install("cffi"); install("pycparser")
            }
        }
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.core:core-ktx:1.15.0")
    // inference des reseaux de neurones de homr, comme dans Andromr (segmentation + encodeur : LiteRT ; decodeur : ONNX Runtime)
    implementation("com.google.ai.edge.litert:litert:2.1.6")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.27.0")
}
