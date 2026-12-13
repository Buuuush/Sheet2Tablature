# Accordéon Scan

App Android autonome (pas de PC, pas de serveur) : photo, PDF ou MusicXML → tablature pour accordéon diatonique.

- **Lecture des photos et scans : homr**, le moteur d'[Andromr](https://github.com/aicelen/Andromr) (réseaux de neurones exécutés sur
  le téléphone avec LiteRT et ONNX Runtime). Oemer a été retiré.
- **MusicXML / MXL et PDF « vectoriels »** (MuseScore, Finale…) : lus directement, sans reconnaissance optique (résultat exact).
- **Tablature** : le cœur Python de `accordeon_tab` (boutons, soufflet, basses), embarqué avec Chaquopy. Le dessin et l'export PDF
  sont faits par l'app (`TabRenderer.kt`).

## Premier lancement
Les modèles de homr (3 fichiers, 61 Mo) ne sont pas dans l'APK : l'app les télécharge **une seule fois** depuis les publications
d'Andromr (`github.com/aicelen/Andromr`, v1.0) après un clic sur « Télécharger », avec vérification SHA256. C'est la seule utilisation
d'Internet ; ensuite tout fonctionne hors connexion.

## Compiler sans ordinateur (GitHub Actions)
1. Créer un dépôt GitHub et y envoyer **le contenu** de ce dossier (le dossier `.github` doit être à la racine du dépôt, à côté de `android/`).
2. Onglet **Actions** → « Compiler l'APK » → **Run workflow** (décocher « Inclure la lecture des PDF » si la compilation échoue sur un paquet PDF).
3. Au bout de 10 à 20 minutes, télécharger l'artefact **accordeon-scan-apk** (zip contenant `app-debug.apk`), l'installer (sources inconnues autorisées).
   En cas d'échec, ouvrir le journal de l'étape « Compiler » : il nomme le paquet Python manquant.

## Compiler sur ordinateur
1. Android Studio (Ladybug ou plus récent), JDK 17, ouvrir `android/`.
2. Synchroniser Gradle (Internet requis), lancer sur un téléphone arm64 (ou émulateur x86_64).
3. Si un paquet Python n'existe pas pour Android chez Chaquopy, la synchronisation échoue en le nommant. Les PDF (`scipy`, `pypdfium2`,
   `pdfplumber`, `pypdf`) se désactivent avec `-PwithPdf=false`. `opencv-python-headless` et `musicxml` sont indispensables à la lecture des photos.

## Ce qui a été vérifié (sur PC, Python 3.12) et ce qui ne l'a pas été
- Vérifié : photo → homr → MusicXML → tablature (image de test d'Andromr, ~12 s sur PC), MusicXML, PDF vectoriel, téléchargement
  et vérification des modèles, cas « modèles absents ».
- **Non vérifié, à essayer sur téléphone** : la compilation de l'APK, le pont Java (`Bridge.java`, qui lit/écrit les tenseurs par fichiers
  autour des classes d'Andromr), les versions des paquets Python proposées par Chaquopy, la durée et la mémoire sur un vrai téléphone, l'affichage de la tablature.

## Précision de lecture
homr se trompe parfois (notes, rythmes, mesures, armures) : relire le résultat et comparer avec la partition. Un MusicXML corrigé
(MuseScore) donne toujours le meilleur résultat.

## Licences
Le code d'Andromr/homr (dossiers `python/homr` et `java/com/aicelen/andromr`) est sous **AGPL-3.0** (`LICENSE-AGPL-3.0`, `OSS-LICENSES-ANDROMR.txt`) ;
`accordeon_tab` est sous GPL-3.0 (`LICENSE`, `NOTICE`). L'ensemble de l'application est donc à distribuer sous AGPL-3.0, code source compris.
