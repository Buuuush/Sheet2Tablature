"""Accords lus par OCR dans la bande au-dessus des portees, pour les PDF dont le texte est en contours.

Les lignes de portee et les barres de mesure restent des vecteurs : on retrouve donc les portees, on lit la bande au-dessus
de chaque systeme avec tesseract, on ne garde que les mots qui sont des noms d'accords (anglais, italien, allemand), et on
les place par mesure et par temps. Sert a COMPLETER les accords que l'OMR a manques, jamais a les remplacer.
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Tuple

from . import diag
from .chordnames import parse_chord_name
from .marks import keyword_for_text

OCR_MARKS: List[Tuple[int, str]] = []     # renvois lus dans la bande (D.C...) : (mesure globale, mot-cle)
Found = Tuple[int, float, str]          # (index de mesure global, position dans la mesure 0..1, figure d'accord)


def _clean_token(t: str) -> str:
    t = t.strip().strip("()[]{}.,;:|_")
    t = re.sub(r"^[Il|!\d]{1,2}[.,]\s*", "", t)   # numero de volta colle a l'accord : '1.Em', 'I1.Em'
    return t.replace("\u2019", "'")


def _gap_threshold(gaps_sp: List[float]) -> float:
    """Separe 'meme systeme' (petits ecarts) de 'systeme suivant' (grands ecarts) au plus grand saut relatif entre ecarts.
    Si tous les ecarts se ressemblent (< 25 % de saut), chaque portee est un systeme."""
    g = sorted(gaps_sp)
    if len(g) < 2:
        return 0.0
    best_ratio, cut = 1.0, 0.0
    for a, b in zip(g, g[1:]):
        if a > 0 and b / a > best_ratio:
            best_ratio, cut = b / a, (a * b) ** 0.5
    return cut if best_ratio >= 1.25 else 0.0


def _system_tops(staves) -> List[int]:
    gaps = [(staves[i].ys[0] - staves[i - 1].ys[-1]) / staves[i].sp for i in range(1, len(staves))]
    cut = _gap_threshold(gaps)
    return [i for i in range(len(staves)) if i == 0 or (staves[i].ys[0] - staves[i - 1].ys[-1]) / staves[i].sp > cut]


def _measure_intervals(vsegs, st) -> List[Tuple[float, float]]:
    h = st.ys[-1] - st.ys[0]
    bars = sorted({round(r["x0"], 1) for r in vsegs
                   if r["height"] >= h - 2 and abs(r["top"] - st.ys[0]) < 2 and r["width"] < 0.4 * st.sp
                   and st.x0 - 2 <= r["x0"] <= st.x1 + 2})
    merged: List[float] = []
    for b in bars:                                  # barres doubles / epaisses : on fusionne celles qui se touchent
        if merged and b - merged[-1] < 1.0 * st.sp:
            continue
        merged.append(b)
    ivs = [(a, b) for a, b in zip(merged, merged[1:])]
    if ivs and ivs[0][1] - ivs[0][0] < 14 * st.sp:   # en-tete seul (cle, armure, chiffrage, debut de reprise)
        ivs = ivs[1:]
    return [iv for iv in ivs if iv[1] - iv[0] > 4 * st.sp]


def _tesseract_tsv(path: Path) -> List[dict]:
    out = subprocess.run(["tesseract", str(path), "stdout", "--psm", "11", "-l", "eng", "tsv"],
                         capture_output=True, text=True, timeout=120).stdout
    return [r for r in csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE)
            if (r.get("text") or "").strip() and float(r.get("conf") or -1) >= 0]


class _Geo:
    """Geometrie de page : portees de tete de systeme (ys0, sp, x0, x1, intervalles de mesure) et rendu a l'echelle voulue."""

    def __init__(self, systems, render, bottoms=None, bars=None):
        self.bars = bars or []          # pour chaque systeme : positions des barres (apres filtrage des barres parasites)
        self.systems = systems          # liste de (ys0, sp, x0, x1, [(a, b), ...])
        self.render = render            # echelle -> image PIL en niveaux de gris
        self.bottoms = bottoms or []    # pour chaque systeme : y de la derniere ligne de sa derniere portee


def _geo_pdf(pdf) -> Optional[_Geo]:
    import pdfplumber
    import pypdfium2 as pdfium

    from . import pdfvec
    with pdfplumber.open(str(pdf)) as doc:
        pg = doc.pages[0]
        staves = pdfvec._find_staves(pg)
        vsegs = pdfvec._vsegments(pg)
    if not staves:
        return None
    systems = []
    for ti in _system_tops(staves):
        st = staves[ti]
        systems.append((st.ys[0], st.sp, st.x0, st.x1, _measure_intervals(vsegs, st)))
    doc2 = pdfium.PdfDocument(str(pdf))
    return _Geo(systems, lambda sc: doc2[0].render(scale=sc).to_pil().convert("L"))


def _runs(mask) -> List[Tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _drop_spurious_bars(bars: List[float]) -> List[Tuple[float, float]]:
    """Retire les barres parasites (hampe de pleine hauteur, double barre) : une barre est retiree si elle cree un
    intervalle < 30 % de la mediane, ou si elle coupe en deux un intervalle normal (deux moities de la mediane).
    Le 1er intervalle (en-tete ou anacrouse) est toujours conserve."""
    bars = list(bars)
    changed = True
    while changed and len(bars) > 3:
        changed = False
        widths = [b - a for a, b in zip(bars, bars[1:])]
        med = sorted(widths[1:] or widths)[len(widths[1:] or widths) // 2]
        for k in range(1, len(widths)):
            w = widths[k]
            if w < 0.3 * med:                                    # intervalle minuscule : fusion avec le voisin le plus etroit
                nb = k - 1 if (k + 1 >= len(widths) or widths[k - 1] <= widths[k + 1]) else k + 1
                del bars[k if nb == k - 1 else k + 1]
                changed = True
                break
            if k + 1 < len(widths) and w < 0.8 * med and widths[k + 1] < 0.8 * med \
                    and 0.7 * med <= w + widths[k + 1] <= 1.3 * med:
                del bars[k + 1]                                  # deux moities d'une meme mesure
                changed = True
                break
    return [(a, b) for a, b in zip(bars, bars[1:])]


def _groups(lines, lo, hi, tol):
    out, i = [], 0
    while i + 4 < len(lines):
        grp = lines[i:i + 5]
        gaps = [grp[k + 1] - grp[k] for k in range(4)]
        if max(gaps) - min(gaps) < tol * gaps[0] + 1.5 and lo < gaps[0] < hi:
            out.append(grp)
            i += 5
        else:
            i += 1
    return out


def _geo_image(path) -> Optional[_Geo]:
    """Portees et barres de mesure retrouvees dans une image (projections horizontale puis verticale)."""
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im.convert("RGBA"))
    gray = im.convert("L")
    dark = np.asarray(gray) < 140
    H, W = dark.shape
    rows = dark.sum(axis=1)
    lines = [(a + b) / 2 for a, b in _runs(rows > 0.35 * rows.max()) if b - a < 12]
    staves = _groups(lines, 5, 0.02 * W + 10, 0.12)
    if staves:                                  # 2e passe : portees courtes (derniere ligne d'une seule mesure)
        sp0 = (staves[0][-1] - staves[0][0]) / 4
        weak = [(a + b) / 2 for a, b in _runs(rows > 0.07 * rows.max()) if b - a < 12]
        for grp in _groups(weak, 0.92 * sp0, 1.08 * sp0, 0.05):
            if all(abs(grp[0] - st[0]) > 2 * sp0 for st in staves):
                staves.append(grp)
        staves.sort(key=lambda g: g[0])
    if not staves:
        return None
    sps = [(g[-1] - g[0]) / 4 for g in staves]
    cut = _gap_threshold([(staves[i][0] - staves[i - 1][-1]) / sps[i] for i in range(1, len(staves))])
    systems, bottoms, all_bars = [], [], []
    for gi, grp in enumerate(staves):
        sp = sps[gi]
        if gi and (grp[0] - staves[gi - 1][-1]) / sp <= cut:
            if bottoms:
                bottoms[-1] = grp[-1]
            continue                            # portee d'un meme systeme (basses...) : ignoree
        band = dark[int(grp[0]):int(grp[-1]) + 1, :]
        line_cols = band[int(2 * sp):int(2.2 * sp), :] if band.shape[0] > 2.2 * sp else band
        ink = np.where(line_cols.sum(axis=0) > 0)[0]
        if len(ink) == 0:
            continue
        x0, x1 = int(ink.min()), int(ink.max())
        full = band.sum(axis=0) >= 0.93 * band.shape[0]             # une barre de mesure traverse toute la portee
        bars: List[float] = []
        for a, b in _runs(full):
            if x0 - 3 <= a <= x1 + 3:
                c = (a + b) / 2
                if not bars or c - bars[-1] > 1.0 * sp:
                    bars.append(c)
        ivs = _drop_spurious_bars(bars)
        all_bars.append(([ivs[0][0]] + [b for _, b in ivs]) if ivs else [])
        if ivs and ivs[0][1] - ivs[0][0] < 14 * sp and len(ivs) > 1 and ivs[0][1] - ivs[0][0] > 0 and ivs[0][0] - x0 < 3 * sp:
            ivs = ivs[1:]                                             # en-tete seul (cle, armure, chiffrage)
        systems.append((grp[0], sp, float(x0), float(x1), [iv for iv in ivs if iv[1] - iv[0] > 4 * sp]))
        bottoms.append(grp[-1])
    return _Geo(systems, lambda sc: gray.resize((max(1, int(W * sc)), max(1, int(H * sc)))), bottoms, all_bars)


def _combine_marks(marks: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """'D.S. al Coda' lu en mots separes : D.S. + Coda sur la meme mesure -> un seul renvoi « D.S. al Coda »."""
    joined = {"DS": {"Coda": "DSalCoda", "Fine": "DSalFine"}, "DC": {"Coda": "DCalCoda", "Fine": "DCalFine"}}
    out = list(marks)
    for mi, kw in marks:
        for second, merged in joined.get(kw, {}).items():
            if (mi, second) in out:
                out = [x for x in out if x not in ((mi, kw), (mi, second))] + [(mi, merged)]
    return sorted(set(out))


def ocr_chords(src: str | Path, geo: Optional[_Geo] = None) -> Optional[Tuple[List[Found], int]]:
    """Retourne (accords trouves, nombre total de mesures vues sur la page) ou None si la geometrie est inutilisable.

    `src` : PDF (portees vectorielles) ou image PNG/JPEG (portees retrouvees dans les pixels).
    """
    try:
        src = Path(src)
        if geo is None:
            geo = _geo_image(src) if src.suffix.lower() in (".png", ".jpg", ".jpeg") else _geo_pdf(src)
        if geo is None or not geo.systems:
            return None
        sp0 = geo.systems[0][1]
        scales = [max(0.3, min(4.0, k / sp0)) for k in (16.0, 28.0)]      # deux resolutions : l'OCR est capricieux
        pages = [geo.render(sc) for sc in scales]
        found: List[Found] = []
        marks: List[Tuple[int, str]] = []
        total = 0
        seen: set = set()
        with tempfile.TemporaryDirectory() as td:
            for si, (ys0, sp, sx0, sx1, ivs) in enumerate(geo.systems):
                if not ivs:
                    continue
                base = total
                total += len(ivs)
                y0, y1 = ys0 - 9 * sp, ys0 + 0.8 * sp
                for scale, page in zip(scales, pages):
                    box = (int(max(0, sx0 * scale)), int(max(0, y0 * scale)), int(sx1 * scale), int(y1 * scale))
                    band = page.crop(box)
                    band = band.resize((band.width * 2, band.height * 2))
                    cp = Path(td) / f"band{si}_{scale:.2f}.png"
                    band.save(cp)
                    for r in _tesseract_tsv(cp):
                        txt = _clean_token(r["text"])
                        x_pt = (box[0] + int(r["left"]) / 2) / scale
                        k = next((i for i, (a, b) in enumerate(ivs) if a - 0.5 * sp <= x_pt < b), None)
                        if k is None:
                            continue
                        kw = keyword_for_text(txt)
                        if kw is not None and len(txt) > 1:
                            marks.append((base + k, kw))
                            continue
                        fig = parse_chord_name(txt)
                        if fig is None:
                            continue
                        a, b = ivs[k]
                        key = (base + k, fig, round((x_pt - a) / (b - a) * 8))      # meme accord, meme endroit : une fois
                        if key in seen:
                            continue
                        seen.add(key)
                        found.append((base + k, max(0.0, min(0.999, (x_pt - a) / (b - a))), fig))
        OCR_MARKS[:] = _combine_marks(sorted(set(marks)))
        return found, total
    except Exception as exc:
        diag.swallowed("chordocr.ocr_chords", exc)
        return None


def merge_into_piece(piece, found: List[Found], total: int) -> List[str]:
    """Ajoute les accords absents ; signale les desaccords sans rien ecraser. Retourne des messages."""
    from music21 import harmony as m21harmony

    from .analysis import _harmony_bass, _harmony_ext, _harmony_quality
    from .model import Harmony
    msgs: List[str] = []
    if total != len(piece.measures):
        if not found and not OCR_MARKS:
            return []                                   # rien lu dans la bande (partition sans accords) : pas de message
        seen = ", ".join(f"{kw} (vers la mesure {mi + 1})" for mi, kw in OCR_MARKS)
        chords = " ".join(f for _, _, f in sorted(found, key=lambda t: (t[0], t[1])))
        return [f"Accords/renvois lus par OCR NON appliques : {total} mesures vues sur la page, {len(piece.measures)} lues par l'OMR "
                f"(une mesure perdue ?), donc placement impossible. Renvois vus : {seen or 'aucun'}. Accords vus : {chords or 'aucun'}."]
    existing = list(getattr(piece, "_chord_symbols", None) or piece.harmonies)
    added, conflicts = 0, 0
    seen_in_measure: dict = {}
    for mi, frac, fig in sorted(found, key=lambda t: (t[0], t[1])):
        m = piece.measures[mi]
        j = seen_in_measure.get(mi, 0)
        seen_in_measure[mi] = j + 1
        if j == 0:
            off = Fraction(0)                                       # 1er accord : sur le 1er temps
        else:                                                       # suivants : temps entier le plus proche (x peu fiable)
            off = Fraction(max(1, round(frac * float(m.nominal))))
            if off >= m.nominal:
                continue
        start = m.start + off
        near = [h for h in existing if m.start - Fraction(1, 64) <= h.start < m.start + m.length]
        try:
            cs = m21harmony.ChordSymbol(fig)
            root = cs.root()
        except Exception as exc:
            diag.swallowed("chordocr.merge_into_piece", exc)
            continue
        if root is None:
            continue
        same = [h for h in near if abs(h.start - start) <= Fraction(1, 2) + Fraction(1, 64)]
        if same:
            if same[0].root_pc != root.pitchClass:
                conflicts += 1
            continue
        if any(h.root_pc == root.pitchClass for h in near) and not off:
            continue
        existing.append(Harmony(start, root.pitchClass, _harmony_quality(getattr(cs, "chordKind", "")), "chord-symbol",
                                _harmony_ext(getattr(cs, "chordKind", "")), _harmony_bass(cs)))
        added += 1
    new_marks = [(mi, kw) for mi, kw in OCR_MARKS if mi < len(piece.measures) and (mi, kw) not in piece.marks]
    for mk in new_marks:
        piece.marks.append(mk)
    existing.sort(key=lambda h: h.start)
    piece._chord_symbols = existing
    piece.harmonies = list(existing)
    if added:
        msgs.append(f"{added} accord(s) lu(s) par OCR dans la bande des accords (l'OMR les avait manques).")
    if new_marks:
        msgs.append("Renvoi(s) lu(s) par OCR : " + ", ".join(f"{kw} (mesure {mi + 1})" for mi, kw in new_marks) + ".")
    if conflicts:
        msgs.append(f"{conflicts} accord(s) lu(s) par OCR different(s) de ceux de l'OMR : ceux de l'OMR sont conserves - a verifier.")
    return msgs
