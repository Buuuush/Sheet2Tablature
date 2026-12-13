"""Reconnaissance optique de partition (OMR) : image / PDF -> MusicXML.

Moteurs pris en charge :
  * Audiveris (recommande ; Java 21+) : lit directement PDF et images, multi-pages.
        - executable `Audiveris` / `audiveris` dans le PATH, ou variable d'environnement AUDIVERIS.
  * homr, le moteur d'Andromr (https://github.com/aicelen/Andromr, AGPL-3.0) : images (les PDF sont d'abord convertis en PNG),
        modeles de reseaux de neurones executes sur le telephone (LiteRT / ONNX Runtime) : aucun serveur.

Un fichier deja au format MusicXML (.musicxml, .xml, .mxl) est utilise tel quel : c'est aussi le
meilleur moyen de corriger a la main une reconnaissance imparfaite (MuseScore, etc.).
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from . import diag

MUSICXML_EXT = {".musicxml", ".xml", ".mxl"}
MIDI_EXT = {".mid", ".midi"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}


class OMRError(RuntimeError):
    pass


# Delais maximaux (secondes) des programmes externes : un moteur bloque ne doit pas figer tout un lot.
# Reglables par variables d'environnement (ACCORDEON_TAB_TIMEOUT_AUDIVERIS, ACCORDEON_TAB_TIMEOUT_AUDIVERIS).
def _timeout(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(f"ACCORDEON_TAB_TIMEOUT_{name}", default)))
    except ValueError:
        return default


def run_bounded(cmd: List[str], *, what: str, timeout: int, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    """subprocess.run avec delai maximal ; leve OMRError (message clair) si le programme manque ou depasse le delai."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise OMRError(f"{what} n'a pas termine en {timeout // 60} min : abandon. Fichier tres lourd ou programme bloque "
                       f"(delai reglable : variable ACCORDEON_TAB_TIMEOUT_{what.split()[0].upper()}, en secondes).") from e
    except OSError as e:
        raise OMRError(f"{what} n'a pas pu etre lance ({e}).") from e


def validate_source(path: Path) -> None:
    """Verifie que le PDF / l'image est lisible AVANT de chercher un moteur : evite un faux « aucun moteur OMR trouve »."""
    ext = path.suffix.lower()
    if not path.exists():
        raise OMRError(f"Fichier introuvable : {path}")
    if path.stat().st_size == 0:
        raise OMRError(f"{path.name} est vide (0 octet).")
    if ext == ".pdf":
        try:
            import pypdfium2 as pdfium
            n = len(pdfium.PdfDocument(str(path)))
        except Exception as e:
            raise OMRError(f"{path.name} n'est pas un PDF lisible (fichier corrompu, incomplet ou protege) : {e}") from e
        if n == 0:
            raise OMRError(f"{path.name} ne contient aucune page.")
    elif ext in IMAGE_EXT:
        try:
            from PIL import Image
            with Image.open(path) as im:
                im.verify()
        except Exception as e:
            raise OMRError(f"{path.name} n'est pas une image lisible ({e}).") from e
    elif ext in MUSICXML_EXT:
        try:
            _read_xml(path)                                     # bien forme ? (lecture sure, defusedxml)
        except Exception as e:
            raise OMRError(f"{path.name} n'est pas un MusicXML valide (fichier tronque ou corrompu) : {e}") from e


def _find(env: str, names: List[str]) -> Optional[str]:
    v = os.environ.get(env)
    if v and (Path(v).exists() or shutil.which(v)):
        return v
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


def find_audiveris() -> Optional[str]:
    found = _find("AUDIVERIS", ["Audiveris", "audiveris"])
    if found:
        return found
    from .setup_tools import find_installed_audiveris
    return find_installed_audiveris()


def find_andromr() -> Optional[str]:
    """homr (moteur d'Andromr) est un paquet Python embarque : present s'il est importable. Les modeles se verifient a part."""
    import importlib.util
    return "homr" if importlib.util.find_spec("homr") else None


def available_engines() -> List[str]:
    out = []
    if find_audiveris():
        out.append("audiveris")
    if find_andromr():
        out.append("andromr")
    return out


def pdf_to_images(pdf: Path, outdir: Path, dpi: int = 300) -> List[Path]:
    try:
        import pypdfium2 as pdfium
    except ImportError as e:  # pragma: no cover
        raise OMRError("pypdfium2 est requis pour lire les PDF scannes avec homr (pip install pypdfium2).") from e
    outdir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf))
    paths = []
    for i in range(len(doc)):
        img = doc[i].render(scale=dpi / 72).to_pil().convert("RGB")
        p = outdir / f"{pdf.stem}_p{i + 1:03d}.png"
        img.save(p)
        paths.append(p)
    return paths


TARGET_INTERLINE = 18        # px : taille d'interligne ou Audiveris lit le mieux (mesure sur Petit chien)
MAX_PIXELS = 19_000_000      # Audiveris refuse > 20 millions de pixels


def estimate_interline(img) -> Optional[float]:
    """Estime l'interligne (px) : mode de (epaisseur de ligne + blanc entre lignes) sur des colonnes de l'image."""
    import numpy as np
    g = np.asarray(img.convert("L"))
    h, w = g.shape
    step = max(1, w // 400)
    binary = g[:, ::step] < 140
    whites, blacks = [], []
    for col in binary.T:
        d = np.diff(col.astype(np.int8))
        edges = np.flatnonzero(d) + 1
        if len(edges) < 8:
            continue
        runs = np.diff(np.concatenate(([0], edges, [h])))
        first_black = bool(col[0])
        # runs alternent : indices pairs = couleur de depart
        for i, r in enumerate(runs):
            is_black = first_black if i % 2 == 0 else not first_black
            (blacks if is_black else whites).append(int(r))
    if not whites or not blacks:
        return None
    wh = np.bincount(np.clip(whites, 0, 200), minlength=201)
    bl = np.bincount(np.clip(blacks, 0, 60), minlength=61)
    w_mode = int(np.argmax(wh[3:150])) + 3          # blanc entre deux lignes de portee
    b_mode = int(np.argmax(bl[1:30])) + 1           # epaisseur d'une ligne de portee
    return float(w_mode + b_mode)


def boost_ink(img, threshold: int = 215, thicken: int = 3):
    """Renforce les traits fins/gris (portees, hampes en 'hairline' des PDF) : seuil haut puis leger epaississement."""
    from PIL import ImageFilter
    bw = img.point(lambda v: 0 if v < threshold else 255)
    if thicken and thicken > 1:
        bw = bw.filter(ImageFilter.MinFilter(thicken))
    return bw


def prepare_image(src, dest: Path, *, dpi: int = 300, page: int = 0,
                  target: float = TARGET_INTERLINE, boost: bool = False) -> Path:
    """Rend (PDF) ou charge (image) puis met a l'echelle pour que l'interligne vaille ~`target` px."""
    from PIL import Image
    src = Path(src)
    if src.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(src))
        img = doc[page].render(scale=dpi / 72).to_pil().convert("L")
    else:
        img = Image.open(src).convert("L")
    if boost:
        img = boost_ink(img)
    il = estimate_interline(img)
    if il and il > 4:
        f = target / il
        w, h = img.size
        f = min(f, (MAX_PIXELS / (w * h)) ** 0.5)
        if abs(f - 1) > 0.08:
            img = img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
            print(f"[omr] interligne mesure {il:.1f}px -> image mise a l'echelle x{f:.2f}", file=sys.stderr)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


def pdf_page_count(pdf: Path) -> int:
    import pypdfium2 as pdfium
    return len(pdfium.PdfDocument(str(pdf)))


OCR_LANGS = "fra+eng"


@functools.lru_cache(maxsize=None)          # une seule question / un seul message par execution, meme pour un PDF multi-pages
def _tessdata(auto_install: bool = True) -> Optional[str]:
    """Dossier des modeles Tesseract complets (eng/fra) ; telecharges automatiquement s'ils manquent."""
    from .setup_tools import ensure_ocr_models, have_ocr_models, tessdata_dir
    if have_ocr_models():
        return str(tessdata_dir())
    cands = [os.environ.get("TESSDATA_PREFIX"), "/opt/tessdata", "/usr/share/tesseract-ocr/5/tessdata",
             "/usr/share/tesseract-ocr/4.00/tessdata", "/usr/share/tessdata",
             str(Path.home() / ".audiveris" / "tessdata"), r"C:\Program Files\Tesseract-OCR\tessdata"]
    for c in cands:
        if c and Path(c).is_dir() and any(Path(c).glob("*.traineddata")) and \
                all((Path(c) / f"{l}.traineddata").exists() and (Path(c) / f"{l}.traineddata").stat().st_size > 20_000_000
                    for l in ("eng",)):
            return c
    if auto_install:
        try:
            return str(ensure_ocr_models())
        except Exception as e:
            print(f"[omr] modeles OCR indisponibles ({e}) : titres et accords ne seront pas lus.", file=sys.stderr)
    return None


def _run_audiveris(exe: str, src: Path, work: Path) -> Path:
    from .setup_tools import check_java
    java_msg = check_java()
    if java_msg:
        raise OMRError(java_msg)
    out = work / "audiveris"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-batch", "-transcribe", "-export"]
    tessdata = _tessdata()
    if tessdata:
        cmd += ["-option", "org.audiveris.omr.text.Language.defaultSpecification=" + OCR_LANGS]
    cmd += ["-output", str(out), str(src)]
    env = dict(os.environ)
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata
    proc = run_bounded(cmd, what="Audiveris", timeout=_timeout("AUDIVERIS", 30 * 60), env=env)
    found = sorted(list(out.rglob("*.mxl")) + list(out.rglob("*.musicxml")) + list(out.rglob("*.xml")),
                   key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)])
    if not found:
        raise OMRError("Audiveris n'a produit aucun MusicXML.\n" + (proc.stdout + proc.stderr)[-1500:])
    if len(found) == 1:
        return found[0]
    # Audiveris decoupe parfois une page en plusieurs « mouvements » : on les recolle dans l'ordre
    print(f"[omr] Audiveris a produit {len(found)} mouvements ({', '.join(p.name for p in found)}) : "
          f"fusion dans l'ordre.", file=sys.stderr)
    return merge_pages(found, work / f"{src.stem}_merged.musicxml")


MODELS_MISSING = "MODELES_ABSENTS"


def _run_andromr(img: Path, work: Path) -> Path:
    """Une image -> MusicXML avec homr (segmentation + transformeur). Les modeles doivent etre deja telecharges."""
    from homr import models
    if models.missing():
        raise OMRError(f"{MODELS_MISSING}: modeles de lecture absents ({', '.join(models.missing())}).")
    out = work / "andromr"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{img.stem}.musicxml"
    try:
        from homr.main import homr
        homr(str(img), str(dest))
    except Exception as e:                                          # homr leve des Exception generiques ("No staffs found"...)
        raise OMRError(f"homr n'a pas pu lire {img.name} : {e}") from e
    if not dest.exists():
        raise OMRError(f"homr n'a produit aucun MusicXML pour {img.name}.")
    return dest


def score_musicxml(path: Path) -> Tuple[float, int]:
    """(part de mesures de duree exacte, nombre de notes) : mesure de qualite d'une lecture, pour choisir entre moteurs."""
    from collections import Counter

    import music21 as m21
    score = m21.converter.parse(str(path))
    parts = list(score.parts) if hasattr(score, "parts") else [score]     # Score, ou Part seule
    if not parts:
        return 0.0, 0
    ms = list(parts[0].getElementsByClass(m21.stream.Measure))
    n_notes = len(list(parts[0].recurse().notes))
    durs = [round(float(m.highestTime), 3) for m in ms]
    if not durs or n_notes == 0:
        return 0.0, n_notes
    ts = next(iter(parts[0].recurse().getElementsByClass(m21.meter.TimeSignature)), None)
    nominal = round(float(ts.barDuration.quarterLength), 3) if ts is not None else Counter(durs).most_common(1)[0][0]
    core = durs[1:-1] if len(durs) > 2 else durs                  # anacrouse et derniere mesure peuvent etre incompletes
    return sum(1 for d in core if d == nominal) / len(core), n_notes


def _read_xml(path: Path):
    """Lit un .musicxml ou un .mxl (zip) et retourne la racine XML."""
    import zipfile

    from defusedxml import ElementTree as ET  # lecture sure : pas d'entites externes ni de « bombes » XML
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as z:
            root_file = None
            if "META-INF/container.xml" in z.namelist():
                c = ET.fromstring(z.read("META-INF/container.xml"))
                rf = c.find(".//rootfile")
                root_file = rf.get("full-path") if rf is not None else None
            if not root_file:
                root_file = next(n for n in z.namelist() if n.endswith(".xml") and not n.startswith("META-INF"))
            return ET.fromstring(z.read(root_file))
    return ET.parse(path).getroot()


def merge_pages(xml_paths: List[Path], dest: Path) -> Path:
    """Concatene les mesures de plusieurs fichiers (pages / mouvements) en un seul MusicXML.

    Fusion directe au niveau XML (music21 reecrirait et decouperait les mesures mal reconnues).
    """
    import xml.etree.ElementTree as ET
    roots = [_read_xml(Path(p)) for p in xml_paths]
    base = roots[0]
    base_parts = base.findall("part")
    for r in roots[1:]:
        parts = r.findall("part")
        if len(parts) != len(base_parts):
            print(f"[omr] attention : nombre de portees different ({len(parts)} / {len(base_parts)}) "
                  f"- fusion partielle.", file=sys.stderr)
        for bp, np_ in zip(base_parts, parts):
            for meas in np_.findall("measure"):
                bp.append(meas)
    for bp in base_parts:
        for i, meas in enumerate(bp.findall("measure"), start=1):
            meas.set("number", str(i))
    ET.ElementTree(base).write(dest, encoding="utf-8", xml_declaration=True)
    return dest


def to_musicxml(path: str | Path, workdir: str | Path, engine: str = "auto", dpi: int = 300,
                prepare: bool = True, interline: float = TARGET_INTERLINE,
                auto_install: bool = True) -> Path:
    """Retourne le chemin d'un fichier MusicXML (ou MIDI) lisible par music21."""
    path = Path(path)
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in MUSICXML_EXT or ext in MIDI_EXT:
        return path
    if ext != ".pdf" and ext not in IMAGE_EXT:
        raise OMRError(f"Format non pris en charge : {ext}")

    validate_source(path)                                       # PDF/image illisible : message exact, avant toute recherche de moteur
    engines = available_engines()
    refused = ""
    if engine in ("auto", "audiveris", "both") and "audiveris" not in engines and auto_install:
        try:
            from .setup_tools import InstallRefused, ensure_audiveris
            try:
                ensure_audiveris()
                engines = available_engines()
            except InstallRefused as e:
                refused = str(e)
        except Exception as e:
            print(f"[omr] installation d'Audiveris impossible : {e}", file=sys.stderr)
    if engine == "andromr" and "andromr" not in engines:
        raise OMRError("homr (Andromr) est introuvable : paquet Python `homr` absent.")
    if engine in ("auto", "both"):
        if not engines:
            raise OMRError(
                "Aucun moteur OMR trouve" + (f" ({refused})" if refused else "") + ". Installez Audiveris "
                "(https://github.com/Audiveris/audiveris, Java 21+ ; ou relancez avec --oui pour qu'il soit telecharge), "
                "ou fournissez directement un fichier MusicXML (.musicxml/.mxl) exporte depuis MuseScore.")

    def run_audiveris() -> Path:
        exe = find_audiveris()
        if not exe:
            raise OMRError("Audiveris introuvable (PATH ou variable AUDIVERIS).")
        if not prepare:
            return _run_audiveris(exe, path, work)
        n = pdf_page_count(path) if ext == ".pdf" else 1
        xmls = []
        for pg in range(n):
            img = prepare_image(path, work / "pages" / f"{path.stem}_p{pg + 1:03d}.png", dpi=dpi, page=pg,
                                target=interline)
            xmls.append(_run_audiveris(exe, img, work / f"p{pg + 1}"))
        return xmls[0] if len(xmls) == 1 else merge_pages(xmls, work / f"{path.stem}_merged.musicxml")

    def run_andromr() -> Path:
        images = pdf_to_images(path, work / "pages_andromr", min(dpi, 200)) if ext == ".pdf" else [path]
        xmls = []
        for img in images:
            print(f"[omr] homr : {img.name}", file=sys.stderr)
            xmls.append(_run_andromr(img, work))
        return xmls[0] if len(xmls) == 1 else merge_pages(xmls, work / f"{path.stem}_merged.musicxml")

    if engine == "audiveris":
        return run_audiveris()
    if engine == "andromr":
        return run_andromr()
    if engine in ("auto", "both"):
        have_a, have_h = "audiveris" in engines, "andromr" in engines
        if not have_a:
            return run_andromr()
        try:
            xml_a = run_audiveris()
        except OMRError as e:
            if not have_h:
                raise
            print(f"[omr] Audiveris a echoue ({str(e)[:80]}...) : essai avec homr.", file=sys.stderr)
            return run_andromr()
        if not have_h:
            return xml_a
        q_a = score_musicxml(xml_a)
        if engine == "auto" and q_a[0] >= 0.85 and q_a[1] > 0:
            return xml_a                                           # Audiveris suffit : pas de second moteur
        print(f"[omr] Audiveris : {q_a[0]:.0%} des mesures de duree exacte, {q_a[1]} notes - comparaison avec homr...",
              file=sys.stderr)
        try:
            xml_h = run_andromr()
            q_h = score_musicxml(xml_h)
        except Exception as e:
            print(f"[omr] homr indisponible ({str(e)[:80]}) : resultat d'Audiveris conserve.", file=sys.stderr)
            return xml_a
        better = q_h[0] > q_a[0] + 0.10 or (q_a[1] == 0 and q_h[1] > 0)
        print(f"[omr] homr : {q_h[0]:.0%}, {q_h[1]} notes -> {'homr retenu' if better else 'Audiveris retenu'}.",
              file=sys.stderr)
        return xml_h if better else xml_a
    raise OMRError(f"Moteur OMR inconnu : {engine}")
