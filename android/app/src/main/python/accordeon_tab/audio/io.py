"""Lecture des fichiers audio (decodage, extrait, etiquettes ID3)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

from .. import diag

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma"}


class AudioError(RuntimeError):
    """Erreur claire (fichier illisible, dependance absente...) a montrer a l'utilisateur."""


def ffmpeg_timeout() -> int:
    """Delai maximal (s) d'une execution de ffmpeg ; reglable par ACCORDEON_TAB_TIMEOUT_FFMPEG."""
    import os
    try:
        return max(1, int(os.environ.get("ACCORDEON_TAB_TIMEOUT_FFMPEG", 600)))
    except ValueError:
        return 600


def probe_duration(path: str | Path) -> Optional[float]:
    """Duree en secondes sans decoder le fichier (mutagen, soundfile) ; None si on ne sait pas."""
    path = Path(path)
    try:
        import mutagen
        f = mutagen.File(str(path))
        if f is not None and getattr(f, "info", None) is not None and getattr(f.info, "length", None):
            return float(f.info.length)
    except Exception as exc:                                  # noqa: BLE001 - simple indication : on retombe sur la lecture
        diag.swallowed("io.probe_duration", exc)
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate)
    except Exception as exc:                                  # noqa: BLE001
        diag.swallowed("io.probe_duration", exc)
    return None


def parse_time(s) -> Optional[float]:
    """'1:05', '0:12.5', '75' -> secondes ; None si vide."""
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return float(s)
    parts = str(s).strip().split(":")
    try:
        sec = 0.0
        for p in parts:
            sec = sec * 60 + float(p)
        return sec
    except ValueError as exc:
        raise AudioError(f"temps illisible : '{s}' (attendu 75, 1:15 ou 0:12.5)") from exc


def load_audio(path: str | Path, sr: int = 22050, start: Optional[float] = None, end: Optional[float] = None):
    """Retourne (signal mono float32 normalise, sr). Utilise ffmpeg s'il est la, sinon soundfile + librosa."""
    import numpy as np
    path = Path(path)
    if not path.exists():
        raise AudioError(f"fichier introuvable : {path}")
    ff = shutil.which("ffmpeg")
    y = None
    if ff:
        cmd = [ff, "-v", "error"]
        if start:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(path)]
        if end is not None:
            cmd += ["-t", f"{max(0.0, end - (start or 0.0)):.3f}"]
        cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=ffmpeg_timeout())
        except subprocess.TimeoutExpired as e:
            raise AudioError(f"ffmpeg n'a pas termine en {ffmpeg_timeout() // 60} min sur {path.name} : abandon "
                             f"(delai reglable : variable ACCORDEON_TAB_TIMEOUT_FFMPEG, en secondes).") from e
        if proc.returncode == 0 and proc.stdout:
            y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        elif proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            raise AudioError(f"ffmpeg n'a pas pu lire {path.name} : {err[-1] if err else 'erreur inconnue'}")
    if y is None:
        try:
            import librosa
            y, _ = librosa.load(str(path), sr=sr, mono=True, offset=start or 0.0,
                                duration=None if end is None else max(0.0, end - (start or 0.0)))
        except ImportError as exc:
            raise AudioError("ffmpeg est introuvable et librosa n'est pas installe : impossible de lire l'audio. "
                             "Installez ffmpeg (Linux/WSL : sudo apt install ffmpeg ; macOS : brew install ffmpeg ; "
                             "Windows : winget install ffmpeg) ou lancez accordeon-tab --installer-audio.") from exc
        except Exception as e:
            raise AudioError(f"lecture impossible de {path.name} : {e}") from e
    if y.size < sr * 2:
        raise AudioError(f"audio trop court ou vide ({y.size / sr:.1f} s) : {path.name}")
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32), sr


def read_tags(path: str | Path) -> Tuple[str, str]:
    """(titre, artiste) lus des balises ID3 / Vorbis / MP4 ; '' si absents ou valeurs par defaut."""
    try:
        import mutagen
        f = mutagen.File(str(path), easy=True)
        if f is None:
            return "", ""
        def one(k):
            v = f.get(k)
            return (v[0] if isinstance(v, list) and v else (v or "")).strip() if v else ""
        title, artist = one("title"), one("artist")
        bad = {"track 01", "track 1", "unknown", "untitled", "piste 01", "piste 1", "sans titre"}
        if title.lower() in bad:
            title = ""
        if artist.lower() in bad:
            artist = ""
        return title, artist
    except Exception as exc:
        diag.swallowed("io.read_tags", exc)
        return "", ""
