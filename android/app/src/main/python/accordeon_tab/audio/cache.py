"""Cache de la detection des notes (TODO_AUDIO M8) : la detection (Basic Pitch / pYIN) est l'etape lente ; tout le reste est recalcule en un instant.

Cle = empreinte SHA256 du fichier + extrait + moteur + seuils + version de la bibliotheque. Stocke dans ~/.accordeon_tab/cache/audio.
Une erreur de cache (disque plein, fichier abime) n'est jamais fatale : on recalcule (visible avec --debug).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import List, Optional

from .. import diag
from .melody import NoteEv

SCHEMA = 1
MAX_BYTES = 200 * 1024 * 1024          # au-dela, les plus anciennes entrees sont supprimees


def cache_dir() -> Path:
    from ..setup_tools import home
    return home() / "cache" / "audio"


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_key(path: Path, **params) -> str:
    blob = json.dumps({"schema": SCHEMA, "file": file_digest(path), **params}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()[:40]


def load(key: str) -> Optional[List[NoteEv]]:
    f = cache_dir() / f"{key}.json"
    try:
        data = json.loads(f.read_text(encoding="utf8"))
        if data.get("schema") != SCHEMA:
            return None
        f.touch()                                              # « utilise recemment » pour le menage
        return [NoteEv(float(s), float(e), int(m), float(a)) for s, e, m, a in data["events"]]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        diag.swallowed("cache.load", exc)
        return None


def store(key: str, events: List[NoteEv]) -> None:
    try:
        d = cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.json.part"
        tmp.write_text(json.dumps({"schema": SCHEMA, "events": [[e.start, e.end, e.midi, e.amp] for e in events]}), encoding="utf8")
        os.replace(tmp, d / f"{key}.json")
        _prune(d)
    except OSError as exc:
        diag.swallowed("cache.store", exc)


def _prune(d: Path) -> None:
    files = sorted((f for f in d.glob("*.json")), key=lambda f: f.stat().st_mtime)
    total = sum(f.stat().st_size for f in files)
    while files and total > MAX_BYTES:
        f = files.pop(0)
        total -= f.stat().st_size
        f.unlink(missing_ok=True)


def clear() -> int:
    n = 0
    for f in cache_dir().glob("*.json*"):
        f.unlink(missing_ok=True)
        n += 1
    return n
