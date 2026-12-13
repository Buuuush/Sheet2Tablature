"""Commande `accordeon-tab --diagnostic` : verifie d'un coup tout ce dont la conversion peut avoir besoin."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List

OK, WARN, FAIL = "OK", "ATTENTION", "MANQUE"


@dataclass
class Check:
    name: str
    status: str            # OK | ATTENTION | MANQUE
    detail: str
    needed_for: str = ""   # ce qui ne marchera pas sans lui
    required: bool = False  # True : sans lui, aucune tablature PDF ne peut etre produite


def _first_line(cmd: List[str], timeout: int = 30) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return ((r.stdout or r.stderr).strip().splitlines() or [""])[0]
    except (OSError, subprocess.SubprocessError):
        return ""


def run_checks() -> List[Check]:
    from . import setup_tools as st
    out: List[Check] = []
    v = sys.version_info
    out.append(Check("Python", OK if v >= (3, 9) else FAIL, f"{v.major}.{v.minor}.{v.micro} ({platform.system()})", required=True))

    try:
        from .render import find_lilypond
        exe = find_lilypond()
        out.append(Check("LilyPond", OK, f"{exe} - {_first_line([exe, '--version'])}", "dessin du PDF/PNG de tablature", True))
    except Exception as e:
        out.append(Check("LilyPond", FAIL, str(e).split(". ")[0], "dessin du PDF/PNG de tablature", True))

    from .omr import find_andromr, find_audiveris
    jmsg = st.check_java()
    out.append(Check(f"Java >= {st.JAVA_MIN}", FAIL if jmsg else OK,
                     jmsg or f"Java {st.java_major()}", "lecture OMR avec Audiveris (PDF scannes, images)"))
    aud = find_audiveris()
    out.append(Check("Audiveris", OK if aud else WARN,
                     aud or f"absent : une conversion de PDF proposera la version epinglee {st.AUDIVERIS_VERSION} (ou --oui)",
                     "PDF sans police musicale lisible, PNG/JPG"))
    out.append(Check("Tesseract", OK if shutil.which("tesseract") else WARN,
                     shutil.which("tesseract") or "absent (sudo apt install tesseract-ocr)", "lecture du tempo et des accords dans l'image"))
    out.append(Check("Modeles OCR (Audiveris)", OK if st.have_ocr_models() else WARN,
                     str(st.tessdata_dir()) if st.have_ocr_models() else "absents : leur telechargement sera propose a la premiere lecture OMR",
                     "titres et textes lus par Audiveris"))
    out.append(Check("ffmpeg", OK if shutil.which("ffmpeg") else WARN,
                     shutil.which("ffmpeg") or "absent (sudo apt install ffmpeg)", "option audio : lecture MP3/M4A/OGG, fichier d'ecoute"))
    out.append(Check("Composants audio", OK if st.audio_ready() else WARN,
                     "librosa, onnxruntime, basic-pitch, mutagen presents" if st.audio_ready()
                     else "absents (accordeon-tab --installer-audio, dans un environnement virtuel)", "option audio (mp3 -> tablature)"))
    hom = find_andromr()
    out.append(Check("homr / Andromr (OMR par reseaux de neurones)", OK if hom else WARN, hom or "absent : Audiveris seul", ""))
    for mod in ("music21", "pypdfium2", "pdfplumber", "pypdf", "defusedxml"):
        try:
            __import__(mod)
            out.append(Check(f"Module {mod}", OK, "present", required=True))
        except ImportError:
            out.append(Check(f"Module {mod}", FAIL, f"absent : pip install {mod}", required=True))
    try:
        from .keyboard import available_keyboards
        out.append(Check("Claviers", OK, ", ".join(available_keyboards()), required=True))
    except Exception as e:
        out.append(Check("Claviers", FAIL, f"claviers.json invalide : {e}", required=True))
    out.append(Check("Dossier de travail", OK, str(st.home())))
    if os.environ.get("VIRTUAL_ENV") or st.in_virtualenv():
        out.append(Check("Environnement virtuel", OK, sys.prefix))
    else:
        out.append(Check("Environnement virtuel", WARN, "non (recommande : python3 -m venv .venv)"))
    return out


def print_checks(checks: List[Check]) -> int:
    width = max(len(c.name) for c in checks)
    for c in checks:
        print(f"  [{c.status:9s}] {c.name:{width}s}  {c.detail}" + (f"   -> sert a : {c.needed_for}" if c.needed_for and c.status != OK else ""))
    bad = [c for c in checks if c.required and c.status == FAIL]
    print()
    print("Pret : une conversion MusicXML -> tablature est possible." if not bad else
          "NON PRET : " + ", ".join(c.name for c in bad) + " manque(nt).")
    return 1 if bad else 0
