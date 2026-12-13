"""Installation automatique des dependances de l'OMR (sans droits administrateur).

Tout est place dans `~/.accordeon_tab/` (ou $ACCORDEON_TAB_HOME) :
  * tessdata/   : modeles Tesseract complets eng + fra (mode « legacy » exige par Audiveris) ;
  * audiveris/  : Audiveris extrait du paquet officiel (GitHub), VERSION EPINGLEE et somme SHA256 verifiee.

Rien n'est telecharge ni installe sans l'accord de l'utilisateur (question posee dans le terminal, ou option --oui).
Les paquets Python ne sont JAMAIS installes pendant une conversion : voir `ensure_module` et `ensure_audio`.

Validé ici : Linux (paquet .deb extrait avec dpkg-deb). Windows (.msi via `msiexec /a`) et macOS (.dmg)
sont implementes mais N'ONT PAS ETE TESTES.
LilyPond n'est pas installe par ce module (voir le message d'erreur du rendu).
"""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

# Modeles Tesseract : commit EPINGLE du depot tesseract-ocr/tessdata (et non la branche « main », qui bouge) + SHA256.
TESSDATA_COMMIT = "ced78752cc61322fb554c280d13360b35b8684e4"
TESSDATA_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata/" + TESSDATA_COMMIT + "/{lang}.traineddata"
TESS_LANGS = ("eng", "fra")
TESS_MIN_SIZE = {"eng": 20_000_000, "fra": 10_000_000}          # taille minimale d'un modele « legacy » valide
TESS_SHA256 = {
    "eng": "daa0c97d651c19fba3b25e81317cd697e9908c8208090c94c3905381c23fc047",
    "fra": "eac01c1d72540d6090facb7b2f42dd0a2ee8fc57c5be1b20548ae668e2761913",
}

# Audiveris : version EPINGLEE, URL directes (aucune interrogation de GitHub, donc ni limite de debit ni analyse de HTML)
# et somme SHA256 de chaque paquet. Pour changer de version : modifier AUDIVERIS_VERSION et recalculer les sommes
# (sha256sum) a partir de la page officielle https://github.com/Audiveris/audiveris/releases
AUDIVERIS_VERSION = "5.11.0"
AUDIVERIS_BASE = "https://github.com/Audiveris/audiveris/releases/download/" + AUDIVERIS_VERSION + "/"
# cle : (systeme, variante) -> (nom du fichier, taille attendue en octets, SHA256)
AUDIVERIS_ASSETS: Dict[str, tuple] = {
    "ubuntu22.04": ("Audiveris-5.11.0-ubuntu22.04-x86_64.deb", 78_048_872,
                    "ae714594f40e54b1a4951fc3f914f08ae38fe5d07b7f2283b1a904fdb6e0a318"),
    "ubuntu24.04": ("Audiveris-5.11.0-ubuntu24.04-x86_64.deb", 77_716_868,
                    "f20113aaa33b3149ec8d6a09b2a7963360e65fafd92d69389987a85bbc3ec7a3"),
    "windows": ("Audiveris-5.11.0-windows-x86_64.msi", 85_062_430,
                "ac221b0d39a90e32b7f43dbf9f5d5a45ff8b5424076af21b65278955688dac71"),
    "macos-arm64": ("Audiveris-5.11.0-macosx-arm64.dmg", 84_929_243,
                    "17491af8b6d40153b031dd1f0815e37213f0999ef23f10586af46706e59b2eb6"),
    "macos-x86_64": ("Audiveris-5.11.0-macosx-x86_64.dmg", 87_065_977,
                     "11794424c6f1698617836a77d2c5818c46405a3fe7388281c623c4e383fa33cb"),
}
JAVA_MIN = 21                                                   # version majeure minimale de Java pour Audiveris 5.x
SUBPROCESS_TIMEOUT = 15 * 60                                    # delai maximal (s) d'une installation externe (dpkg-deb, msiexec...)

# Reponse a la question « telecharger / installer ? » : None = demander, True = oui d'office (--oui), False = jamais
_ASSUME: Optional[bool] = None


class InstallRefused(RuntimeError):
    """L'utilisateur a refuse (ou aucune reponse n'est possible) : rien n'a ete telecharge ni installe."""


def set_assume_yes(value: Optional[bool]) -> None:
    global _ASSUME
    _ASSUME = value


def confirm(question: str) -> bool:
    """Demande l'accord de l'utilisateur. Sans terminal interactif et sans --oui : refus (jamais d'installation silencieuse)."""
    if _ASSUME is not None:
        return _ASSUME
    if not (sys.stdin and sys.stdin.isatty()):
        return False
    try:
        ans = input(f"[installation] {question} [o/N] ").strip().lower()
    except EOFError:
        return False
    return ans in ("o", "oui", "y", "yes")


def home() -> Path:
    return Path(os.environ.get("ACCORDEON_TAB_HOME") or Path.home() / ".accordeon_tab")


def tessdata_dir() -> Path:
    return home() / "tessdata"


def audiveris_dir() -> Path:
    return home() / "audiveris"


def _say(msg: str) -> None:
    print(f"[installation] {msg}", file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, min_size: int = 1, sha256: Optional[str] = None) -> Path:
    """Telecharge `url` dans `dest`. Si `sha256` est donne, le fichier est supprime et une erreur levee en cas de difference."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "accordeon-tab"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done - last > 10 << 20:
                _say(f"  {dest.name} : {done >> 20} / {total >> 20} Mo")
                last = done
    if tmp.stat().st_size < min_size:
        tmp.unlink()
        raise RuntimeError(f"Telechargement incomplet : {url}")
    if sha256 is not None:
        got = sha256_file(tmp)
        if got != sha256.lower():
            tmp.unlink()
            raise RuntimeError(f"Somme SHA256 inattendue pour {dest.name} : {got} au lieu de {sha256}. "
                               f"Fichier supprime, rien n'a ete installe.")
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------
def have_ocr_models(d: Optional[Path] = None) -> bool:
    d = d or tessdata_dir()
    return all((d / f"{lang}.traineddata").exists() and (d / f"{lang}.traineddata").stat().st_size >= TESS_MIN_SIZE[lang]
               for lang in TESS_LANGS)


def ensure_ocr_models() -> Path:
    """Telecharge eng.traineddata et fra.traineddata (legacy) si absents, apres accord de l'utilisateur. Retourne le dossier."""
    d = tessdata_dir()
    missing = [lang for lang in TESS_LANGS
               if not ((d / f"{lang}.traineddata").exists() and (d / f"{lang}.traineddata").stat().st_size >= TESS_MIN_SIZE[lang])]
    if missing and not confirm(f"Telecharger les modeles OCR Tesseract {'+'.join(missing)} (~{sum(TESS_MIN_SIZE[m] for m in missing) >> 20}+ Mo, "
                               f"depot tesseract-ocr/tessdata, commit {TESSDATA_COMMIT[:8]}, SHA256 verifie) dans {d} ?"):
        raise InstallRefused("Telechargement des modeles OCR non autorise (relancer avec --oui pour l'accepter).")
    for lang in missing:
        _say(f"Telechargement du modele OCR '{lang}' (une seule fois)...")
        _download(TESSDATA_URL.format(lang=lang), d / f"{lang}.traineddata", TESS_MIN_SIZE[lang], TESS_SHA256[lang])
    return d


# ---------------------------------------------------------------------------
def java_major() -> Optional[int]:
    """Version majeure de Java (ex. 21), ou None si Java est absent ou illisible."""
    import re
    java = shutil.which("java")
    if not java:
        return None
    try:
        r = subprocess.run([java, "-version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'version "(\d+)(?:\.(\d+))?', r.stderr + r.stdout)
    if not m:
        return None
    major = int(m.group(1))
    return int(m.group(2) or 0) if major == 1 else major          # « 1.8.0 » = Java 8


def check_java() -> Optional[str]:
    """None si Java >= JAVA_MIN est disponible, sinon un message expliquant le probleme."""
    v = java_major()
    if v is None:
        return f"Java est introuvable ou illisible : Audiveris exige Java {JAVA_MIN} ou plus (https://adoptium.net)."
    if v < JAVA_MIN:
        return f"Java {v} detecte : Audiveris exige Java {JAVA_MIN} ou plus (https://adoptium.net)."
    return None


def _pick_asset() -> Optional[tuple]:
    """(nom, taille, sha256) du paquet Audiveris epingle qui convient a ce systeme, ou None."""
    sysname, machine = platform.system(), platform.machine().lower()
    if sysname == "Linux":
        if machine not in ("x86_64", "amd64"):
            return None
        ver = ""
        try:
            for line in Path("/etc/os-release").read_text().splitlines():
                if line.startswith("VERSION_ID="):
                    ver = line.split("=")[1].strip('"')
        except OSError:
            pass
        return AUDIVERIS_ASSETS["ubuntu22.04" if ver.startswith("22") else "ubuntu24.04"]
    if sysname == "Windows":
        return AUDIVERIS_ASSETS["windows"]
    if sysname == "Darwin":
        return AUDIVERIS_ASSETS["macos-arm64" if "arm" in machine else "macos-x86_64"]
    return None


def find_installed_audiveris() -> Optional[str]:
    root = audiveris_dir()
    if not root.exists():
        return None
    pats = ["**/bin/Audiveris", "**/Audiveris.exe", "**/Audiveris.app/Contents/MacOS/Audiveris", "**/Audiveris"]
    for pat in pats:
        for p in root.glob(pat):
            if p.is_file() and not p.name.endswith((".jar", ".cfg")):
                return str(p)
    return None


def ensure_audiveris() -> str:
    """Telecharge et extrait Audiveris (version epinglee, SHA256 verifie) dans ~/.accordeon_tab/audiveris, apres accord.

    Retourne le chemin de l'executable. Leve InstallRefused si l'utilisateur refuse.
    """
    existing = find_installed_audiveris()
    if existing:
        return existing
    pick = _pick_asset()
    if not pick:
        raise RuntimeError(f"Aucun paquet Audiveris {AUDIVERIS_VERSION} pour {platform.system()} {platform.machine()} : "
                           f"installez-le a la main (https://github.com/Audiveris/audiveris/releases).")
    asset, size, sha = pick
    url = AUDIVERIS_BASE + asset
    if not confirm(f"Audiveris est introuvable. Telecharger {asset} (~{size >> 20} Mo) depuis {url} "
                   f"(SHA256 verifie : {sha[:12]}...) et l'extraire dans {audiveris_dir()} ?"):
        raise InstallRefused("Installation d'Audiveris non autorisee (relancer avec --oui, ou installez Audiveris vous-meme "
                             "puis definissez la variable AUDIVERIS).")
    dl = home() / "downloads" / asset
    if dl.exists() and sha256_file(dl) != sha:
        dl.unlink()                                                 # fichier corrompu ou remplace : on retelecharge
    if not dl.exists():
        _say(f"Telechargement d'Audiveris {AUDIVERIS_VERSION} (une seule fois)...")
        _download(url, dl, 10_000_000, sha)
    dest = audiveris_dir()
    dest.mkdir(parents=True, exist_ok=True)
    _say(f"Extraction de {asset}...")
    sysname = platform.system()
    if sysname == "Linux":
        if not shutil.which("dpkg-deb"):
            raise RuntimeError("dpkg-deb est requis pour extraire le paquet .deb (systeme Debian/Ubuntu).")
        subprocess.run(["dpkg-deb", "-x", str(dl), str(dest)], check=True, timeout=SUBPROCESS_TIMEOUT)
    elif sysname == "Windows":
        subprocess.run(["msiexec", "/a", str(dl), "/qn", f"TARGETDIR={dest}"], check=True, timeout=SUBPROCESS_TIMEOUT)
    elif sysname == "Darwin":
        mnt = home() / "dmg_mount"
        mnt.mkdir(parents=True, exist_ok=True)
        subprocess.run(["hdiutil", "attach", str(dl), "-mountpoint", str(mnt), "-nobrowse", "-quiet"],
                       check=True, timeout=SUBPROCESS_TIMEOUT)
        try:
            for app in mnt.glob("*.app"):
                shutil.copytree(app, dest / app.name, dirs_exist_ok=True)
        finally:
            subprocess.run(["hdiutil", "detach", str(mnt), "-quiet"], check=False, timeout=120)
    exe = find_installed_audiveris()
    if not exe:
        raise RuntimeError(f"Audiveris extrait dans {dest} mais l'executable est introuvable.")
    try:
        os.chmod(exe, 0o755)
    except OSError:
        pass
    _say(f"Audiveris pret : {exe}")
    msg = check_java()
    if msg:
        _say("ATTENTION : " + msg)
    return exe


# ---------------------------------------------------------------------------
# paquets de l'option audio : basic-pitch est installe SANS ses dependances (ses metadonnees imposent TensorFlow sous Python >= 3.11,
# inutile ici : le modele ONNX est embarque et onnxruntime suffit)
_AUDIO_PIP = ["librosa", "soundfile", "mutagen", "onnxruntime", "resampy", "pretty_midi", "mir_eval", "scikit-learn"]
_AUDIO_PIP_NODEPS = ["basic-pitch"]


def audio_ready() -> bool:
    from importlib.util import find_spec
    return all(find_spec(m) is not None for m in ("librosa", "onnxruntime", "basic_pitch", "mutagen"))


def in_virtualenv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def audio_install_commands() -> List[List[str]]:
    """Les commandes pip exactes que `--installer-audio` lancera (affichees avant d'agir)."""
    base = [sys.executable, "-m", "pip", "install"]
    return [base + list(_AUDIO_PIP), base + _AUDIO_PIP_NODEPS + ["--no-deps"]]


def ensure_audio() -> bool:
    """Retourne True si les composants de l'option audio sont disponibles.

    Cette fonction N'INSTALLE RIEN : l'installation se fait uniquement via `accordeon-tab --installer-audio`
    (voir `install_audio`). Pendant une conversion, un composant manquant est simplement signale.
    """
    return audio_ready()


def install_audio(log=_say) -> bool:
    """Installe les composants de l'option audio, apres accord, et UNIQUEMENT dans un environnement virtuel.

    Jamais de `--break-system-packages` : hors environnement virtuel, on explique comment en creer un.
    """
    if audio_ready():
        log("Composants audio deja presents.")
        return True
    if not in_virtualenv():
        log("Vous n'etes pas dans un environnement virtuel Python : l'installation audio est refusee pour ne pas modifier "
            "le Python du systeme. Creez-en un, par exemple :\n"
            "    python3 -m venv ~/.accordeon_tab/venv && ~/.accordeon_tab/venv/bin/pip install accordeon-tab\n"
            "    ~/.accordeon_tab/venv/bin/accordeon-tab --installer-audio")
        return False
    cmds = audio_install_commands()
    log("Commandes qui vont etre lancees dans l'environnement " + sys.prefix + " :")
    for c in cmds:
        log("    " + " ".join(c))
    if not confirm("Installer ces paquets ?"):
        log("Installation annulee (relancer avec --oui pour l'accepter sans question).")
        return False
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
        if r.returncode != 0:
            log("  echec pip : " + (r.stderr.strip().splitlines() or ["?"])[-1])
            return False
    import importlib
    importlib.invalidate_caches()
    return audio_ready()


def ensure_module(import_name: str, pip_name: Optional[str] = None) -> bool:
    """Importe un module Python. N'installe RIEN : s'il manque, retourne False (l'appelant explique quoi faire)."""
    import importlib
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        _say(f"Module Python '{import_name}' manquant. Installez-le vous-meme : pip install {pip_name or import_name}")
        return False
