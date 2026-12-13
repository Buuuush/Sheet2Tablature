"""Tempo : option --tempo et lecture automatique par OCR quand la partition le donne mais que l'OMR ne l'a pas transmis.

L'OCR lit « = 110 » mais pas la figure de note : l'unite est supposee etre la noire (a verifier dans le rapport).
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from . import diag

_LILY_UNITS = {"1", "2", "4", "8", "16", "2.", "4.", "8."}


def parse_tempo(s: str) -> str:
    """'110' -> '4=110' ; '8=160' -> '8=160' ; '4.=60' -> '4.=60'. Leve ValueError si incomprehensible."""
    m = re.fullmatch(r"\s*(?:(\d{1,2}\.?)\s*=\s*)?(\d{2,3})\s*", s or "")
    if not m or (m.group(1) and m.group(1) not in _LILY_UNITS):
        raise ValueError(f"tempo incomprehensible : '{s}' (exemples : 110, 4=110, 8=160, 4.=60)")
    return f"{m.group(1) or '4'}={int(m.group(2))}"


# mots de tempo italiens -> noires par minute (valeurs usuelles, approximatives : toujours signalees a verifier)
WORD_BPM = {"grave": 40, "largo": 50, "larghetto": 60, "lento": 55, "adagio": 66, "andante": 80, "andantino": 90,
            "moderato": 108, "allegretto": 112, "allegro": 126, "vivace": 150, "vivacissimo": 168, "presto": 180,
            "prestissimo": 200}


def default_tempo(time_sig: str) -> str:
    """Tempo par defaut (quand rien n'est lu) selon la pulsation de la mesure : noire = 100 pour les mesures a 4,
    blanche = 60 en 2/2 ou 3/2 (alla breve), noire pointee = 60 en 6/8, 9/8, 12/8."""
    m = re.match(r"\s*(\d+)\s*/\s*(\d+)", time_sig or "")
    if not m:
        return "4=100"
    n, d = int(m.group(1)), int(m.group(2))
    if d == 2:
        return "2=60"
    if d == 8 and n in (6, 9, 12):
        return "4.=60"
    return "4=100"


def tempo_from_word(text: str) -> Optional[Tuple[str, int, str]]:
    """'Allegro moderato' -> ('4', 116, 'allegro moderato') ; None si aucun mot de tempo connu.

    Mot compose (« allegro moderato », « andante con moto ») : le mot le plus precis (le plus long) est retenu ; « moderato »
    precede par « allegro » donne la moyenne des deux."""
    words = re.findall(r"[a-zA-Z]+", (text or "").lower())
    known = [w for w in words if w in WORD_BPM]
    if not known:
        return None
    if len(known) >= 2 and "moderato" in known and known[0] != "moderato":
        bpm = (WORD_BPM[known[0]] + WORD_BPM["moderato"]) // 2
    else:
        bpm = WORD_BPM[known[0]]
    return "4", bpm, " ".join(words)


def _page_image(src: Path, tmp: Path) -> Optional[Path]:
    if src.suffix.lower() in (".png", ".jpg", ".jpeg"):
        return src
    if src.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        pg = pdfium.PdfDocument(str(src))[0]
        out = tmp / "page.png"
        scale = min(250 / 72, 2400 / pg.get_size()[0])                 # pages geantes : on borne la taille du rendu
        pg.render(scale=scale).to_pil().convert("RGB").save(out)
        return out
    return None


def _tesseract(path: Path, *args: str) -> str:
    return subprocess.run(["tesseract", str(path), "stdout", *args], capture_output=True, text=True, timeout=90).stdout


def ocr_tempo(src: Path) -> Optional[Tuple[int, List[int]]]:
    """Cherche « = NNN » dans le haut de la 1re page. Retourne (valeur, lectures concurrentes) ou None.

    Les chiffres etroits (« 1 » de 160) sont parfois perdus : on relit la zone a droite du « = » avec plusieurs
    recadrages et on prefere une lecture a 3 chiffres si elle revient au moins deux fois.
    """
    import csv
    import io
    from collections import Counter
    try:
        from PIL import Image, ImageOps
        Image.MAX_IMAGE_PIXELS = None
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            img = _page_image(Path(src), td)
            if img is None:
                return None
            im = Image.open(img).convert("L")
            w, h = im.size
            votes: Counter = Counter()
            for xf, yf in ((1.0, 0.30), (0.5, 0.20), (0.3, 0.17)):          # plusieurs recadrages : l'OCR est capricieux
                box = im.crop((0, 0, int(w * xf), int(h * yf)))
                crop = box.resize((1400, max(1, int(box.height * 1400 / box.width))))
                cp = td / "crop.png"
                crop.save(cp)
                tsv = _tesseract(cp, "--psm", "11", "-l", "eng", "tsv")
                rows = [r for r in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
                        if (r.get("text") or "").strip()]
                for r in rows:
                    t = r["text"]
                    m = re.search(r"[=\u2248]\s*(\d{2,3})$", t)
                    if m:
                        votes[int(m.group(1))] += 1
                    if "=" not in t or re.search(r"\d", t):
                        continue
                    l, tp, wd, ht = int(r["left"]), int(r["top"]), int(r["width"]), int(r["height"])
                    cy = tp + ht // 2
                    # chiffre etroit perdu (le « 1 » de 160) : un trait vertical haut entre le « = » et le nombre lu
                    nxt = [q for q in rows if re.fullmatch(r"\d{2,3}", q["text"]) and int(q["left"]) > l + wd
                           and abs(int(q["top"]) + int(q["height"]) // 2 - cy) < 3 * ht]
                    if nxt:
                        q = min(nxt, key=lambda q: int(q["left"]))
                        qx, qt, qh = int(q["left"]), int(q["top"]), int(q["height"])
                        gap = crop.crop((l + wd + 2, qt, qx - 1, qt + qh)) if qx - 1 > l + wd + 2 else None
                        if gap is not None:
                            import numpy as _np
                            ink = _np.asarray(gap) < 128
                            strokes = int((ink.sum(axis=0) >= 0.4 * qh).sum()) if ink.size else 0   # colonnes presque pleines
                            if strokes >= 2 and int(q["text"]) < 100:
                                votes[100 + int(q["text"])] += 2           # nombre a 2 chiffres precede d'un trait haut : « 1xx »
                    for d in range(0, 61, 6):                               # plusieurs recadrages a droite du signe =
                        x0 = l + wd + d
                        c = crop.crop((x0, max(0, cy - 4 * ht), x0 + 9 * ht, cy + 4 * ht))
                        c = ImageOps.expand(c, border=40, fill=255)
                        c = c.resize((c.width * 2, c.height * 2))
                        cpp = td / "c.png"
                        c.save(cpp)
                        o = _tesseract(cpp, "--psm", "7", "-c", "tessedit_char_whitelist=0123456789").strip()
                        if re.fullmatch(r"\d{2,3}", o):
                            votes[int(o)] += 1
    except Exception as exc:
        diag.swallowed("tempo.ocr_tempo", exc)
        return None
    votes = Counter({v: n for v, n in votes.items() if 30 <= v <= 300})
    if not votes:
        return None
    three = [v for v, n in votes.items() if v >= 100 and n >= 2]
    best = max(three, key=lambda v: votes[v]) if three else votes.most_common(1)[0][0]
    return best, [v for v in votes if v != best]


# ---------------------------------------------------------------------------------------------------------------------
# Lecture du tempo par composantes connexes : « = » reperé, chiffres a droite, figure de note a gauche
# ---------------------------------------------------------------------------------------------------------------------
def _binary(gray_crop):
    import numpy as np
    from skimage.filters import threshold_otsu
    a = np.asarray(gray_crop)
    t = min(threshold_otsu(a), 200) if a.std() > 1 else 128
    return a < t


def _note_figure(mask) -> Optional[str]:
    """Figure de note (« 8 », « 4. »...) d'un masque binaire isole : tete pleine/creuse, hampe, crochets, point."""
    import numpy as np
    from scipy import ndimage as ndi
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    sub = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = sub.shape
    lab, n = ndi.label(sub)
    areas = ndi.sum(sub, lab, range(1, n + 1))
    main = 1 + int(np.argmax(areas))
    body = lab == main                                           # tete + hampe (+ crochet) : le plus gros composant
    dots = [i + 1 for i, a in enumerate(areas) if i + 1 != main and a <= 0.35 * areas[main]]
    # hampe : colonne avec la plus longue serie verticale
    best_col, best_run = 0, 0
    for c in range(w):
        col, run, mx = body[:, c], 0, 0
        for v in col:
            run = run + 1 if v else 0
            mx = max(mx, run)
        if mx > best_run:
            best_col, best_run = c, mx
    has_stem = best_run >= 0.55 * h
    stem_w = 2
    # tete : on retire la hampe (+ marge) et on garde le plus gros composant de la moitie basse
    head_mask = body.copy()
    if has_stem:
        head_mask[:, max(0, best_col - stem_w):best_col + stem_w + 1] = False
    head_mask[: int(0.45 * h), :] = False
    hl, hn = ndi.label(head_mask)
    if hn == 0:
        return None
    hareas = ndi.sum(head_mask, hl, range(1, hn + 1))
    head = hl == 1 + int(np.argmax(hareas))
    harea = float(head.sum())
    filled = float(ndi.binary_fill_holes(head).sum())
    hollow = filled > 1.45 * harea
    # crochets : encre a droite de la hampe, dans la moitie haute
    flags = 0
    if has_stem:
        right = body[: int(0.65 * h), best_col + stem_w + 1:]
        ink_rows = right.any(axis=1)
        ink_area = float(right.sum())
        segs, prev = 0, False
        for v in ink_rows:
            if v and not prev:
                segs += 1
            prev = bool(v)
        if ink_area >= 0.25 * max(harea, 1.0):
            flags = 1 if (segs <= 1 or ink_area < 1.6 * harea) else 2
    unit = "1" if not has_stem else ("2" if hollow else ("4" if flags == 0 else str(8 * flags if flags == 1 else 16)))
    dotted = any(ndi.sum(sub, lab, i) <= 0.35 * harea for i in dots) if dots else False
    return unit + ("." if dotted else "")


def _find_equals(binm):
    """Positions de « = » : deux barres plates superposees. Retourne [(x0, x1, y0, y1)]."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(binm)
    objs = ndi.find_objects(lab)
    bars = []
    for i, sl in enumerate(objs):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if h >= 2 and 6 <= w <= 0.06 * binm.shape[1] and w >= 1.8 * h and (lab[sl] == i + 1).sum() >= 0.55 * w * h:
            bars.append((sl[1].start, sl[1].stop, sl[0].start, sl[0].stop))
    out = []
    # « = » dessine d'un seul tenant (les deux barres se touchent a cause du flou) : un composant dont le profil en lignes
    # montre exactement deux bandes epaisses separees par un creux
    for i, sl in enumerate(objs):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 6 <= w <= 0.06 * binm.shape[1] and 0.5 * w <= h <= 1.8 * w and h >= 6:
            r = (lab[sl] == i + 1).sum(axis=1)
            mid = h // 4 + int(r[h // 4: 3 * h // 4 + 1].argmin())
            if (lab[sl] == i + 1).sum() >= 0.45 * w * h and r[mid] <= 0.55 * r.max() and r[:mid].max() >= 0.7 * w \
                    and r[mid + 1:].max() >= 0.7 * w:
                out.append((sl[1].start, sl[1].stop, sl[0].start, sl[0].stop))
    for a in bars:
        for b in bars:
            if b[2] > a[2]:
                wa, wb, ha = a[1] - a[0], b[1] - b[0], a[3] - a[2]
                gap = b[2] - a[3]
                if abs(a[0] - b[0]) <= 0.35 * wa and abs(wa - wb) <= 0.4 * wa and 0 <= gap <= 3.2 * max(ha, 2):
                    out.append((min(a[0], b[0]), max(a[1], b[1]), a[2], b[3]))
    return out


def _fix_lost_one(bpm: int, reads: List[int], measured: float) -> int:
    """L'OCR perd souvent un « 1 » colle aux autres chiffres (160 -> 60, 110 -> 10). On compare la largeur reelle du bloc
    de chiffres (largeur / hauteur) a celle attendue pour chaque lecture possible : un « 1 » est plus etroit (0,35) que les
    autres chiffres (0,6)."""
    def expected(v: int) -> float:
        return sum(0.35 if ch == "1" else 0.6 for ch in str(v))
    cands = set(reads)
    for v in list(reads):
        t = str(v)
        if len(t) == 2:
            for k in range(3):
                cands.add(int(t[:k] + "1" + t[k:]))
    cands = {c for c in cands if 30 <= c <= 300}
    def support(c: int) -> int:
        """Nombre de lectures OCR qui expliquent c (lue telle quelle, ou c privee d'un de ses « 1 »)."""
        t = str(c)
        return sum(1 for r in reads if str(r) == t or any(t[k] == "1" and t[:k] + t[k + 1:] == str(r) for k in range(len(t))))
    best = min(cands, key=lambda c: (round(abs(expected(c) - measured), 2), -support(c), c % 5 != 0, c), default=bpm)
    return best if abs(expected(best) - measured) <= 0.18 else bpm


def _find_blocks(binm):
    """Petits blocs pleins (un « = » dont les deux barres sont fondues par le flou) : (x0, x1, y0, y1)."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(binm)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 8 <= w <= 0.02 * binm.shape[1] and 0.6 <= h / w <= 1.5 and (lab[sl] == i + 1).sum() >= 0.8 * w * h:
            out.append((sl[1].start, sl[1].stop, sl[0].start, sl[0].stop))
    return out


def read_tempo(src: Path) -> Optional[Tuple[str, int, List[int]]]:
    """(unite lilypond, battements par minute, autres lectures) lus dans la partition, ou None."""
    import numpy as np
    from PIL import Image, ImageOps
    from scipy import ndimage as ndi
    Image.MAX_IMAGE_PIXELS = None
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            img = _page_image(Path(src), td)
            if img is None:
                return None
            im = Image.open(img)
            if im.mode in ("RGBA", "LA"):
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im.convert("RGBA"))
            gray = im.convert("L")
            W, H = gray.size
            crop = gray.crop((0, 0, W, int(H * 0.30)))
            f = 1400.0 / crop.width if crop.width < 1400 else 1.0           # le texte doit faire au moins ~10 px
            if f != 1.0:
                crop = crop.resize((int(crop.width * f), int(crop.height * f)))
            binm = _binary(crop)
            lab, n = ndi.label(binm)
            objs = ndi.find_objects(lab)
            comps = [(sl[1].start, sl[1].stop, sl[0].start, sl[0].stop, int((lab[sl] == i + 1).sum())) for i, sl in enumerate(objs)]
            strict = sorted(_find_equals(binm), key=lambda e: (e[2], e[0]))
            cands = [(e, False) for e in strict] + [(e, True) for e in sorted(_find_blocks(binm), key=lambda e: (e[2], e[0]))]
            for (ex0, ex1, ey0, ey1), loose in cands:
                ew, eh = ex1 - ex0, ey1 - ey0
                cy = (ey0 + ey1) / 2
                # chiffres : composants hauts, a droite, centres sur la meme ligne
                dig = sorted([c for c in comps if c[0] >= ex1 and c[0] - ex1 <= 6 * ew and c[3] - c[2] >= 1.6 * eh
                              and abs((c[2] + c[3]) / 2 - cy) <= 2.0 * eh + 0.8 * (c[3] - c[2]) and c[3] - c[2] <= 9 * eh])
                grp: list = []
                for c in dig:
                    if not grp or c[0] - grp[-1][1] <= 1.3 * max(ew, 6):
                        grp.append(c)
                    else:
                        break
                if not (1 <= len(grp) <= 4):
                    continue
                x0, x1 = min(c[0] for c in grp), max(c[1] for c in grp)
                y0, y1 = min(c[2] for c in grp), max(c[3] for c in grp)
                pad = max(6, (y1 - y0) // 4)
                base = crop.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
                reads: List[int] = []
                for erode in (0, 1, 2, 3):                      # amincir les traits separe les chiffres colles (« 11 »)
                    d = ImageOps.expand(base, border=30, fill=255)
                    d = d.resize((d.width * 3, d.height * 3))
                    if erode:
                        import cv2
                        arr = np.asarray(d)
                        arr = cv2.dilate(arr, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))   # dilater le fond = amincir l'encre
                        d = Image.fromarray(arr)
                    dp = td / f"dig{erode}.png"
                    d.save(dp)
                    for psm in ("7", "8"):
                        o = _tesseract(dp, "--psm", psm, "-c", "tessedit_char_whitelist=0123456789").strip()
                        if re.fullmatch(r"\d{2,3}", o) and 10 <= int(o) <= 300:       # < 30 : un « 1 » a pu etre perdu
                            reads.append(int(o))
                if not reads:
                    continue
                three = [v for v in set(reads) if v >= 100 and reads.count(v) >= 2]
                bpm = max(three, key=reads.count) if three else max(set(reads), key=lambda v: (reads.count(v), v))
                bpm = _fix_lost_one(bpm, reads, (x1 - x0) / max(1, (y1 - y0)))
                if not 30 <= bpm <= 300:
                    continue
                # figure de note : composants a gauche du « = »
                near = [c for c in comps if c[1] <= ex0 and ex0 - c[1] <= 3.5 * ew and ey0 - 4.5 * eh <= (c[2] + c[3]) / 2 <= ey1 + 4.5 * eh
                        and c[3] - c[2] >= 1.2 * eh]
                if loose and not any(c[3] - c[2] >= 2.0 * eh for c in near):
                    continue                                    # bloc plein sans symbole de note a gauche : pas un tempo
                unit = "4"
                if near:
                    nx0, nx1 = min(c[0] for c in near) - 1, max(c[1] for c in near) + 1
                    ny0, ny1 = min(c[2] for c in near) - 1, max(c[3] for c in near) + 1
                    # le point d'une note pointee peut etre a part : on elargit un peu a droite
                    dots_ = [c for c in comps if nx1 <= c[0] <= nx1 + 1.2 * ew and c[3] - c[2] <= 0.9 * (ny1 - ny0) / 2
                             and ny0 <= (c[2] + c[3]) / 2 <= ny1 and c[1] <= ex0 - 0.3 * ew]
                    if dots_:
                        nx1 = max(nx1, max(c[1] for c in dots_) + 1)
                    fig = _note_figure(binm[max(0, ny0):ny1, max(0, nx0):nx1])
                    if fig:
                        unit = fig
                return unit, bpm, sorted(set(reads) - {bpm})
    except Exception as exc:
        diag.swallowed("tempo.read_tempo", exc)
        return None
    return None
