"""Modeles de homr (3 fichiers, ~61 Mo) : telechargement unique depuis les publications d'Andromr, verifie par SHA256."""
from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile

from homr.appglobals import MODEL_BASE_URL, MODEL_HASHES, MODEL_STORAGE, appdata

# archive -> fichier attendu une fois decompresse
TARGETS = {
    "segnet_308_int8.zip": "segnet_308_int8.tflite",
    "encoder_414_int8.zip": "encoder_414_int8.tflite",
    "decoder_414_int8.zip": "decoder_414_int8.onnx",
}


def missing() -> list[str]:
    """Noms des archives dont le modele n'est pas encore sur le telephone."""
    return [z for z, f in TARGETS.items() if not os.path.exists(os.path.join(MODEL_STORAGE, f))]


def _download(zip_name: str, done_before: int, total: int) -> None:
    os.makedirs(MODEL_STORAGE, exist_ok=True)
    part = os.path.join(MODEL_STORAGE, zip_name + ".part")
    sha = hashlib.sha256()
    with urllib.request.urlopen(MODEL_BASE_URL + zip_name, timeout=30) as r, open(part, "wb") as out:
        size = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
            sha.update(chunk)
            got += len(chunk)
            frac = (got / size) if size else 0.0
            appdata.download_progress = int(100 * (done_before + frac) / total)
    if sha.hexdigest() != MODEL_HASHES[zip_name]:
        os.remove(part)
        raise RuntimeError(f"Somme de controle incorrecte pour {zip_name} : telechargement corrompu ou fichier modifie.")
    target = TARGETS[zip_name]
    with zipfile.ZipFile(part) as z:
        member = next((n for n in z.namelist() if os.path.basename(n) == target), None)
        if member is None:
            os.remove(part)
            raise RuntimeError(f"{zip_name} ne contient pas {target}.")
        dest = os.path.join(MODEL_STORAGE, target)
        with z.open(member) as src, open(dest + ".tmp", "wb") as dst:       # nom de fichier impose : jamais le chemin de l'archive
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        os.replace(dest + ".tmp", dest)
    os.remove(part)


def ensure() -> None:
    """Telecharge ce qui manque. Leve une exception avec un message lisible en cas d'echec reseau."""
    todo = missing()
    appdata.download_progress = 0
    for i, z in enumerate(todo):
        appdata.downloaded_assets = f"{i + 1}/{len(todo)}"
        try:
            _download(z, i, len(todo))
        except OSError as e:
            raise RuntimeError(f"Telechargement impossible ({e}). Verifiez la connexion, puis reessayez.") from e
    appdata.download_progress = 100
