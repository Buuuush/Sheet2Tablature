"""Titre, sous-titre, texte de gauche (poete / auteur) et de droite (compositeur) d'une partition.

Sources, par ordre de preference :
  1. les « credits » du MusicXML (Audiveris les remplit par OCR) ;
  2. le calque texte d'un PDF (partitions vectorielles) ;
  3. les metadonnees du PDF (Title / Author) ;
  4. le nom du fichier.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from . import diag

_CHORD_RE = re.compile(
    r"^[A-G][#b\u266f\u266d]?(?:maj|min|dim|aug|sus|add|m|M|\+|-|\u00b0|\u00f8|\u0394|\d|\(|\)|#|b)*"
    r"(?:/[A-G][#b\u266f\u266d]?)?$")
_MUSIC_FONTS = ("toccata", "bravura", "opus", "maestro", "leland", "petaluma", "emmentaler", "musejazz",
                "finale", "sibelius", "feta", "gonville", "musescore")


@dataclass
class Text:
    text: str
    x: float          # centre horizontal
    y: float          # 0 = haut de page, croissant vers le bas
    size: float


@dataclass
class Meta:
    title: str = ""
    subtitle: str = ""
    poet: str = ""        # texte de gauche
    composer: str = ""    # texte de droite (ou unique)
    source: str = ""


def is_chord_like(s: str) -> bool:
    """Vrai pour un symbole d'accord (Am, Dm7, C9, F#m7b5, G/B, A(7)) ou une suite de symboles ('C E', 'AA A')."""
    toks = s.split()
    if not toks:
        return False

    def one(t: str) -> bool:
        return len(t) <= 9 and (bool(_CHORD_RE.match(t)) or bool(re.fullmatch(r"[A-G]{2,4}", t)))
    return all(one(t) for t in toks)


_BOILER = re.compile(r"licen[cs]e|\bCC[\s-]*BY\b|copyright|\u00a9|all rights reserved|https?://|www\.|\bpage\s*\d+", re.I)


def is_boilerplate(s: str) -> bool:
    """Licence, copyright, URL, numero de page : ce n'est ni un titre, ni un sous-titre, ni un auteur."""
    return bool(_BOILER.search(s or ""))


_PLACEHOLDER = re.compile(r"^\s*(sous[\s-]*titre|sub[\s-]*title|titre|title|untitled|sans\s+titre|compositeur|composer|parolier|"
                          r"lyricist|poet|poete|arrangeur|arranger|auteur|author|texte|text|musique|music)\s*\.?\s*$", re.I)


def is_placeholder(s: str) -> bool:
    """Texte par defaut d'un logiciel de notation (« Sous-titre », « Compositeur »...) : ce n'est pas une information de la partition."""
    return bool(_PLACEHOLDER.match(s or ""))


def _norm_key(s: str) -> str:
    return re.sub(r"[\W_]+", " ", (s or "").casefold()).strip()


def dedupe_texts(items: List["Text"]) -> List["Text"]:
    """Supprime les lignes repetees (certains PDF contiennent le meme bloc deux fois : copie cachee, police differente...).
    On garde l'occurrence de plus grande taille (ex. 11 pt visible contre 10 pt cachee), a taille egale la plus haute."""
    best: Dict[str, Text] = {}
    for t in items:
        k = _norm_key(t.text)
        if not k:
            continue
        cur = best.get(k)
        if cur is None or (t.size, -t.y) > (cur.size, -cur.y):
            best[k] = t
    keep = set(map(id, best.values()))
    return [t for t in items if id(t) in keep]


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" \t\r\n-_")


def classify(texts: List[Text], page_width: float) -> Meta:
    """Repartit les textes du haut de page en titre / sous-titre / gauche / droite."""
    items = [t for t in texts if len(t.text.strip()) > 2 and not is_chord_like(t.text)
             and not re.fullmatch(r"[\d\W]+", t.text.strip()) and not is_boilerplate(t.text)
             and not is_placeholder(t.text)]
    items = dedupe_texts(items)
    if not items:
        return Meta()
    top = max(items, key=lambda t: (t.size, -t.y))
    # titre : lignes de meme taille proches de la premiere (titre sur 2 lignes)
    title_parts = sorted([t for t in items if abs(t.size - top.size) <= 0.1 * top.size
                          and abs(t.y - top.y) <= 2.2 * top.size and abs(t.x - page_width / 2) < 0.3 * page_width],
                         key=lambda t: t.y) or [top]
    title = _clean(" ".join(t.text for t in title_parts))
    rest = [t for t in items if t not in title_parts]
    m = Meta(title=title)
    centered = [t for t in rest if abs(t.x - page_width / 2) <= 0.2 * page_width]
    left = [t for t in rest if t.x < 0.4 * page_width and t not in centered]
    right = [t for t in rest if t.x > 0.6 * page_width and t not in centered]
    sub = [t for t in centered if t.size >= 0.6 * top.size]
    small_center = [t for t in centered if t not in sub]
    if sub:
        m.subtitle = _clean(" ".join(t.text for t in sorted(sub, key=lambda t: t.y)))
    if left:
        m.poet = _clean(" \u00b7 ".join(t.text for t in sorted(left, key=lambda t: (round(t.y / 4), t.x))))
    if right:
        m.composer = _clean(" \u00b7 ".join(t.text for t in sorted(right, key=lambda t: (round(t.y / 4), t.x))))
    if small_center:
        txt = _clean(" ".join(t.text for t in sorted(small_center, key=lambda t: t.y)))
        if not m.composer and not (left and not right):
            m.composer = txt
        elif not m.poet:
            m.poet = txt
        else:
            m.subtitle = (m.subtitle + " " + txt).strip()
    return m


# ---------------------------------------------------------------------------
def from_musicxml(path: str | Path) -> Meta:
    """Lit les <credit> d'un MusicXML (Audiveris, MuseScore...) ; ignore les accords pris pour des credits."""
    from .omr import _read_xml
    try:
        root = _read_xml(Path(path))
    except Exception as exc:
        diag.swallowed("metadata.from_musicxml", exc)
        return Meta()
    pw = ph = None
    pl = root.find("defaults/page-layout")
    if pl is not None:
        try:
            pw = float(pl.findtext("page-width"))
            ph = float(pl.findtext("page-height"))
        except (TypeError, ValueError):
            pass
    raw = []
    for c in root.findall("credit"):
        if c.get("page") not in (None, "1"):
            continue
        for w in c.findall("credit-words"):
            txt = (w.text or "").strip()
            if not txt:
                continue
            try:
                x, y = float(w.get("default-x", 0)), float(w.get("default-y", 0))
                size = float(w.get("font-size", 10))
            except ValueError:
                continue
            raw.append((txt, x, y, size, w.get("justify", "")))
    if not raw:
        return Meta()
    ph = ph or max(y for _, _, y, _, _ in raw) + 50
    pw = pw or max(x for _, x, _, _, _ in raw) * 1.1
    texts = []
    for txt, x, y, size, justify in raw:
        top = ph - y                       # distance depuis le haut
        if top > 0.16 * ph:                # le bloc titre est dans le haut de la page
            continue
        # default-x est le bord gauche (justify left) ou le centre (justify center) ou le bord droit
        width = len(txt) * size * 0.5
        cx = x if justify == "center" else (x - width / 2 if justify == "right" else x + width / 2)
        texts.append(Text(txt, cx, top, size))
    m = classify(texts, pw)
    m.source = "credits MusicXML"
    return m


def from_pdf(path: str | Path) -> Meta:
    """Texte du PDF (calque texte) puis metadonnees Title/Author."""
    path = Path(path)
    meta = Meta()
    try:
        from .setup_tools import ensure_module
        ensure_module("pdfplumber")
        ensure_module("pypdf")
        import pdfplumber
        with pdfplumber.open(str(path)) as pdf:
            pg = pdf.pages[0]
            try:
                pg = pg.dedupe_chars(tolerance=1)        # faux gras : certaines polices dessinent chaque lettre plusieurs fois
            except Exception as exc:
                diag.swallowed("metadata.from_pdf", exc)
                pass
            words = pg.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False, use_text_flow=False)
            top_limit = 0.22 * pg.height
            chord_cut = None                              # accords juste au-dessus de la 1re portee (toute langue)
            try:
                from . import pdfvec
                _st = pdfvec._find_staves(pg)
                if _st:
                    chord_cut = _st[0].ys[0] - 6 * _st[0].sp
            except Exception as exc:
                diag.swallowed("metadata.from_pdf", exc)
                pass
            from .chordnames import parse_chord_name
            texts = []
            for w in words:
                if w["top"] > top_limit:
                    continue
                if w["top"] < 0.045 * pg.height or re.match(r"^(https?://|www\.)", w["text"]):
                    continue                                   # en-tete d'impression du navigateur / URL
                if chord_cut is not None and w["top"] >= chord_cut and parse_chord_name(w["text"]):
                    continue
                if any(k in (w.get("fontname") or "").lower() for k in _MUSIC_FONTS):
                    continue
                if is_chord_like(w["text"]):
                    continue
                texts.append(Text(w["text"], (w["x0"] + w["x1"]) / 2, w["top"], float(w["size"])))
            # regrouper les mots d'une meme ligne
            lines: Dict[Tuple[int, float], List[Text]] = {}
            for t in texts:
                lines.setdefault((round(t.y / max(t.size * 0.7, 1)), round(t.size, 1)), []).append(t)
            merged = []
            for ws in lines.values():
                ws.sort(key=lambda t: t.x)
                # separer les groupes eloignes (texte gauche / droite sur la meme ligne)
                group = [ws[0]]
                for t in ws[1:]:
                    if t.x - group[-1].x > 6 * t.size:
                        merged.append(_join(group))
                        group = [t]
                    else:
                        group.append(t)
                merged.append(_join(group))
            meta = classify(merged, pg.width)
            if meta.title:
                meta.source = "texte du PDF"
    except Exception as exc:
        diag.swallowed("metadata.from_pdf", exc)
        pass
    if not meta.title:
        try:
            from pypdf import PdfReader
            info = PdfReader(str(path)).metadata or {}
            meta.title = _clean(str(info.get("/Title", "") or ""))
            meta.composer = meta.composer or _clean(str(info.get("/Author", "") or ""))
            if meta.title:
                meta.source = "metadonnees du PDF"
        except Exception as exc:
            diag.swallowed("metadata.from_pdf", exc)
            pass
    return meta


def _join(group: List[Text]) -> Text:
    return Text(" ".join(t.text for t in group), sum(t.x for t in group) / len(group),
                min(t.y for t in group), max(t.size for t in group))
