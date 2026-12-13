// Miroir de Maven Central chez Google, place en premier : Maven Central renvoie souvent « 429 Too Many Requests »
// aux machines partagees de GitHub Actions. Si un depot echoue, Gradle essaie le suivant.
val centralMirror = "https://maven-central.storage-download.googleapis.com/maven2/"

pluginManagement {
    repositories { google(); maven(url = "https://maven-central.storage-download.googleapis.com/maven2/"); mavenCentral(); gradlePluginPortal() }
}
dependencyResolutionManagement {
    repositories { google(); maven(url = centralMirror); mavenCentral() }
}
rootProject.name = "AccordeonScan"
include(":app")
