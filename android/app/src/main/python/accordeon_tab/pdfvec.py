"""Lecture directe d'un PDF de partition qui embarque une police musicale (pas d'OMR, pas d'erreur de reconnaissance).

Le PDF contient chaque tete de note comme un caractere (avec ses coordonnees exactes), les lignes de portee,
les hampes (fins rectangles), les ligatures (polygones remplis), les barres de mesure et les accords (texte).
On reconstruit la melodie de la main droite, les accords chiffres, les reprises et les voltas, puis on ecrit un
MusicXML qui suit le chemin normal du programme.

Profils de police : `PROFILES`. Un nouveau logiciel de notation = un nouveau profil (codes des glyphes).
Seul le profil « SToccata » est valide (sur Nina.pdf). Les codes des alterations autres que le diese et ceux des
silences autres que la noire sont des hypotheses (non verifiees).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import diag


@dataclass
class Profile:
    name: str
    font_key: str
    head: set
    head_open: set
    flags: set
    dot: str
    clef_g: str
    clef_f: str
    sharp: str
    flat: str
    natural: str
    rest_quarter: set
    rest_other: Dict[str, Fraction] = field(default_factory=dict)
    cy_origin: bool = False              # centre = origine du glyphe (matrice) plutot que top + cy_k x taille
    cy_k: float = 0.496                  # centre vertical d'un glyphe = top + cy_k x taille (depend de la police)
    flag_mode: str = "near"              # 'near' (SToccata) | 'stem' (le crochet part de la hampe : Maestro, MuseScore)
    flag_weight: Dict[str, int] = field(default_factory=dict)   # glyphe de crochet -> nombre de crochets (SMuFL : 16e = 2)
    repeat_dot: str = ""                 # glyphe du point de reprise (sinon : paires de points superposes)
    whole_rest: set = field(default_factory=set)                # silences de ronde (= mesure entiere)
    smufl_digits: bool = False           # chiffres de la police = U+E080..E089
    time_common: set = field(default_factory=set)               # glyphe « c » (4/4)
    time_cut: set = field(default_factory=set)                  # glyphes « C » (code Maestro de l'alla breve, valide sur les gavottes) et « ¢ » (2/2)

    def cy(self, c) -> float:
        # origine du glyphe (ligne de base) quand elle est connue : independante du descripteur de police de chaque PDF
        # (le facteur cy_k varie d'un logiciel a l'autre pour la meme police Maestro)
        if self.cy_origin and "oy" in c:
            return c["oy"]
        return c["top"] + self.cy_k * c["size"]

    def digit(self, c) -> Optional[str]:
        t = c["text"]
        if t.isdigit():
            return t
        if self.smufl_digits and len(t) == 1 and 0xE080 <= ord(t) <= 0xE089:
            return str(ord(t) - 0xE080)
        return None


def _both(*codes: int) -> set:
    """Un meme octet est decode differemment selon l'encodage declare par le PDF (cp1252 ou MacRoman)."""
    out = set()
    for b in codes:
        for enc in ("cp1252", "mac_roman"):
            try:
                out.add(bytes([b]).decode(enc))
            except UnicodeDecodeError:
                pass
    return out


PROFILES = [
    Profile(name="SToccata", font_key="toccata", head={"\u00cf"}, head_open={"\u00fa"}, flags={"J", "j"}, dot=".",
            clef_g="&", clef_f="?", sharp="#", flat="b", natural="n", rest_quarter={"\u00ce"}),
    # Maestro (Finale, Opus...) : memes octets que SToccata (clone) mais decales ; k mesure sur 4 notes de La route des avaloirs
    Profile(name="Maestro", font_key="maestro", head=_both(0xCF), head_open=_both(0xFA), flags={"J", "j"}, dot=".",
            clef_g="&", clef_f="?", sharp="#", flat="b", natural="n", rest_quarter=_both(0xCE),
            rest_other={**{c: Fraction(2) for c in _both(0xEE)},          # silences hors noire : hypotheses non verifiees
                        **{c: Fraction(1, 2) for c in _both(0xE4)}},
            cy_k=0.31, cy_origin=True, flag_mode="stem",
            time_common={"c"}, time_cut={"C", "\u00a2"} | _both(0xA2)),
    # SMuFL (MuseScore : police MScore ; Bravura, Leland, Petaluma partagent les codes). Valide sur lelucidieverberg2026.pdf
    # (MuseScore 3.4.2) : centre = top - 0,865 x taille (verifie sur la clef, les chiffres du chiffrage et les notes).
    Profile(name="SMuFL", font_key="mscore|bravura|leland|petaluma",
            head={"\ue0a4"}, head_open={"\ue0a3", "\ue0a2"}, flags={"\ue240", "\ue241", "\ue242", "\ue243", "\ue244", "\ue245"},
            dot="\ue1e7", clef_g="\ue050", clef_f="\ue062", sharp="\ue262", flat="\ue260", natural="\ue261",
            rest_quarter={"\ue4e5"},
            rest_other={"\ue4e4": Fraction(2), "\ue4e3": Fraction(4), "\ue4e6": Fraction(1, 2), "\ue4e7": Fraction(1, 4)},
            cy_k=-0.865, flag_mode="stem",
            flag_weight={"\ue240": 1, "\ue241": 1, "\ue242": 2, "\ue243": 2, "\ue244": 3, "\ue245": 3},
            repeat_dot="\ue044", whole_rest={"\ue4e3"}, smufl_digits=True,
            time_common={"\ue08a"}, time_cut={"\ue08b"}),
]

_STEPS = "CDEFGAB"
_PC = [0, 2, 4, 5, 7, 9, 11]
_SHARP_ORDER = [3, 0, 4, 1, 5, 2, 6]       # F C G D A E B (indices dans _STEPS)
_FLAT_ORDER = [6, 2, 5, 1, 4, 0, 3]        # B E A D G C F


class VectorError(RuntimeError):
    pass


def detect_profile(path: str | Path) -> Optional[Profile]:
    from .setup_tools import ensure_module
    if not ensure_module("pdfplumber"):
        raise VectorError("le module Python 'pdfplumber' est absent et n'a pas pu etre installe (pip install pdfplumber)")
    import pdfplumber  # ImportError volontairement non avale (voir ensure_module)
    try:
        with pdfplumber.open(str(path)) as pdf:
            fonts = {(c.get("fontname") or "").lower() for c in pdf.pages[0].chars}
    except Exception as exc:
        diag.swallowed("pdfvec.detect_profile", exc)
        return None
    for p in PROFILES:
        if any(k in f for f in fonts for k in p.font_key.split("|")):
            return p
    return None


# ---------------------------------------------------------------------------
@dataclass
class Staff:
    ys: List[float]            # 5 lignes, de haut en bas
    x0: float
    x1: float
    clef: str = ""             # 'G' / 'F'
    system: int = 0

    @property
    def sp(self) -> float:
        return (self.ys[-1] - self.ys[0]) / 4.0


def _hsegments(page) -> List[Tuple[float, float, float]]:
    """Segments horizontaux (y, x0, x1) quel que soit le producteur : `lines` plates et `rects` tres plats."""
    segs = [((l["top"] + l["bottom"]) / 2, l["x0"], l["x1"]) for l in page.lines
            if abs(l["top"] - l["bottom"]) < 0.3 and l["x1"] - l["x0"] > 1.0]
    segs += [((r["top"] + r["bottom"]) / 2, r["x0"], r["x1"]) for r in page.rects
             if r["height"] < 0.9 and r["width"] > 5.0]
    return segs


def _merge_collinear(segs, ytol: float = 0.15, gap: float = 3.0) -> List[Tuple[float, float, float]]:
    """Fusionne les segments de meme ordonnee (a ytol pres) qui se touchent ou sont separes de moins de `gap` pt."""
    out: List[Tuple[float, float, float]] = []
    rows: List[List[Tuple[float, float, float]]] = []
    for sg in sorted(segs):
        if rows and abs(rows[-1][0][0] - sg[0]) <= ytol:
            rows[-1].append(sg)
        else:
            rows.append([sg])
    for row in rows:
        y = sum(r[0] for r in row) / len(row)
        cur = None
        for _, a, b in sorted(row, key=lambda t: t[1]):
            if cur is not None and a - cur[1] <= gap:
                cur[1] = max(cur[1], b)
            else:
                if cur is not None:
                    out.append((y, cur[0], cur[1]))
                cur = [a, b]
        if cur is not None:
            out.append((y, cur[0], cur[1]))
    return out


def _find_staves(page) -> List[Staff]:
    merged = [m for m in _merge_collinear(_hsegments(page)) if m[2] - m[1] > 100]
    by_y: Dict[float, Tuple[float, float]] = {}
    for y, a, b in merged:
        y = round(y, 2)
        by_y[y] = (min(a, by_y.get(y, (1e9, 0))[0]), max(b, by_y.get(y, (0, 0))[1]))
    ys = sorted(by_y)
    staves, i = [], 0
    while i + 4 < len(ys):
        grp = ys[i:i + 5]
        gaps = [grp[k + 1] - grp[k] for k in range(4)]
        if max(gaps) - min(gaps) < 0.06 * gaps[0] + 0.3 and 3.0 < gaps[0] < max(9.0, 0.012 * page.width):
            staves.append(Staff(grp, min(by_y[y][0] for y in grp), max(by_y[y][1] for y in grp)))
            i += 5
        else:
            i += 1
    return staves


def _vsegments(page) -> List[dict]:
    """Segments verticaux (hampes, barres de mesure) sous forme de pseudo-rectangles : `rects` fins et `lines` verticales."""
    out = list(page.rects)
    for l in page.lines:
        if abs(l["x0"] - l["x1"]) < 0.3 and l["bottom"] - l["top"] > 1.0:
            w = max(l.get("linewidth") or 0.0, l["x1"] - l["x0"])
            xc = (l["x0"] + l["x1"]) / 2
            out.append({"x0": xc - w / 2, "x1": xc + w / 2, "top": l["top"], "bottom": l["bottom"],
                        "width": w, "height": l["bottom"] - l["top"]})
    return out


def count_visible_measures(path: str | Path) -> Optional[int]:
    """Nombre de mesures visibles dans un PDF a portees vectorielles (barres de mesure verticales qui traversent une portee ;
    une portee par systeme, la plus riche : piano ou melodie + tablature = un seul compte). None si aucune portee vectorielle.
    Sert de controle de couverture de l'OMR (mesures lues / mesures visibles), independant de la police musicale."""
    import pdfplumber
    total, found = 0, False
    try:
        pdf = pdfplumber.open(str(path))
    except Exception as exc:
        diag.swallowed("pdfvec.count_visible_measures", exc)
        return None
    with pdf:
        for pg in pdf.pages:
            try:
                staves = _find_staves(pg)
            except Exception as exc:
                diag.swallowed("pdfvec.count_visible_measures", exc)
                continue
            if not staves:
                continue
            found = True
            vs = _vsegments(pg)
            groups: List[List[Staff]] = []
            for st in staves:
                if groups and st.ys[0] - groups[-1][-1].ys[-1] < 8 * st.sp:
                    groups[-1].append(st)
                else:
                    groups.append([st])
            for g in groups:
                best = 0
                for st in g:
                    sp = st.sp
                    def _is_bar(r, st=st, g=g, sp=sp) -> bool:
                        """Barre : va exactement du haut au bas de la portee (ou du systeme entier), contrairement a une hampe."""
                        if not (r["x1"] - r["x0"] < 3.5 and st.x0 - 2 <= (r["x0"] + r["x1"]) / 2 <= st.x1 + 2):
                            return False
                        tol = 0.25 * sp
                        return (abs(r["top"] - st.ys[0]) < tol and abs(r["bottom"] - st.ys[-1]) < tol) or \
                               (abs(r["top"] - g[0].ys[0]) < tol and abs(r["bottom"] - g[-1].ys[-1]) < tol)
                    xs = sorted((r["x0"] + r["x1"]) / 2 for r in vs if _is_bar(r))
                    merged: List[float] = []
                    for x in xs:                                   # barre fine + epaisse / points de reprise = une seule barre
                        if merged and x - merged[-1] < 2.5 * sp:
                            merged[-1] = x
                        else:
                            merged.append(x)
                    edges = list(merged)
                    if not edges or edges[0] - st.x0 > 2 * sp:
                        edges.insert(0, st.x0)
                    if edges[-1] < st.x1 - 2 * sp:
                        edges.append(st.x1)
                    best = max(best, len(edges) - 1)
                total += best
    return total if found else None


def _diatonic_to_midi(dia: int, alter: int) -> int:
    octave, step = divmod(dia, 7)
    return 12 * (octave + 1) + _PC[step] + alter


@dataclass
class Head:
    x0: float
    x1: float
    cy: float
    staff: int
    kind: str                 # 'black' | 'open'
    dia: int = 0
    alter: Optional[int] = None
    flags: int = 0
    beams: int = 0
    dots: int = 0
    has_stem: bool = False
    tie_next: bool = False
    tie_prev: bool = False
    measure: int = -1
    size: float = 0.0
    tuplet: int = 0                    # 3 = fait partie d'un triolet (duree x 2/3)


@dataclass
class Rest:
    x0: float
    staff: int
    dur: Fraction
    measure: int = -1
    x1: float = 0.0
    whole: bool = False


def read_pdf(path: str | Path, profile: Optional[Profile] = None) -> dict:
    """Decode TOUTES les pages (les systemes sont enchaines d'une page a l'autre). Retourne un dict (voir `_decode`)
    ou leve VectorError."""
    import pdfplumber
    profile = profile or detect_profile(path)
    if profile is None:
        raise VectorError("police musicale inconnue")
    keys = profile.font_key.split("|")
    infos: List[dict] = []
    with pdfplumber.open(str(path)) as pdf:
        for pg in pdf.pages:
            mchars = [c for c in pg.chars if any(k in (c.get("fontname") or "").lower() for k in keys)]
            for c in mchars:
                if c.get("matrix"):
                    c["oy"] = pg.height - c["matrix"][5]
            if not mchars:
                continue                                   # page sans notation (texte seul)
            staves = _find_staves(pg)
            if not staves:
                continue
            try:
                infos.append(_decode(pg, profile, staves, mchars))
            except VectorError:
                if not infos and pg is pdf.pages[0]:
                    raise
                continue
    if not infos:
        raise VectorError("aucune portee trouvee")
    return _merge_pages(infos)


def _merge_pages(infos: List[dict]) -> dict:
    """Met bout a bout les lectures page par page : numeros de mesure et de systeme decales ; chiffrage et armure de la 1re page."""
    if len(infos) == 1:
        out = dict(infos[0])
        out["pages"] = 1
        return out
    first = infos[0]
    out = {"profile": first["profile"], "staves": [], "heads": [], "rests": [], "measures": [], "chords": [],
           "voltas": [], "time_sig": None, "sharps": first["sharps"], "flats": first["flats"], "sp": first["sp"],
           "grace": 0, "pages": len(infos)}
    msr_off = sys_off = 0
    for inf in infos:
        if out["time_sig"] is None:
            out["time_sig"] = inf["time_sig"]
        for h in inf["heads"]:
            if h.measure >= 0:
                h.measure += msr_off
        for r in inf["rests"]:
            if r.measure >= 0:
                r.measure += msr_off
        n_sys = 1 + max((m["system"] for m in inf["measures"]), default=-1)
        for m in inf["measures"]:
            m["system"] += sys_off
        out["heads"] += inf["heads"]
        out["rests"] += inf["rests"]
        out["measures"] += inf["measures"]
        out["staves"] += inf["staves"]
        out["chords"] += [(mi + msr_off, x, fig) for mi, x, fig in inf["chords"]]
        out["voltas"] += [(n, a + msr_off, b + msr_off) for n, a, b in inf["voltas"]]
        out["grace"] += inf.get("grace", 0)
        msr_off += len(inf["measures"])
        sys_off += n_sys
    return out


def _tiny_clusters(rects, sp: float):
    """Courbes (liaisons) dessinees point par point avec de minuscules rectangles -> boites (x0, x1, y0, y1).

    Regroupement par connexite 2D (rectangles a moins de ~1 pt les uns des autres)."""
    tiny = [r for r in rects if r["width"] < 0.5 and r["height"] < 1.6]
    if not tiny:
        return []
    cell = 1.0
    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(tiny):
        grid.setdefault((int(r["x0"] // cell), int(r["top"] // cell)), []).append(i)
    parent = list(range(len(tiny)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (cx, cy), idxs in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((cx + dx, cy + dy), []):
                    for i in idxs:
                        if i < j and abs(tiny[i]["x0"] - tiny[j]["x0"]) < 1.2 and abs(tiny[i]["top"] - tiny[j]["top"]) < 1.2:
                            parent[find(i)] = find(j)
    comps: Dict[int, List[int]] = {}
    for i in range(len(tiny)):
        comps.setdefault(find(i), []).append(i)
    boxes = []
    for idxs in comps.values():
        rs = [tiny[i] for i in idxs]
        x0, x1 = min(r["x0"] for r in rs), max(r["x1"] for r in rs)
        y0, y1 = min(r["top"] for r in rs), max(r["bottom"] for r in rs)
        if len(rs) >= 20 and x1 - x0 > 2 * sp and (y1 - y0) < 3 * sp:
            boxes.append((x0, x1, y0, y1))
    return boxes


def _decode(pg, pr: Profile, staves: List[Staff], mchars) -> dict:
    rects, curves = _vsegments(pg), pg.curves
    sp = staves[0].sp
    # --- cles -> main droite (cle de sol) ; systemes
    for st in staves:
        near = [c for c in mchars if st.ys[0] - 20 < pr.cy(c) < st.ys[-1] + 25 and c["x0"] < st.x0 + 40
                and c["text"] in (pr.clef_g, pr.clef_f)]
        st.clef = "G" if any(c["text"] == pr.clef_g for c in near) else ("F" if near else "")
    def _joined(prev: Staff, st: Staff) -> bool:
        """Trait vertical de debut de systeme (barre de gauche) qui relie les deux portees."""
        return any(abs(r["x0"] - st.x0) < 2.5 and r["top"] <= prev.ys[0] + sp and r["bottom"] >= st.ys[-1] - sp
                   for r in rects)

    sysi = -1
    lower_g = set()                  # 2e portee en cle de sol d'un systeme (piano : « mains croisees ») : pas une main droite
    for i, st in enumerate(staves):
        prev = staves[i - 1] if i else None
        pair = prev is not None and prev.clef == "G" and st.ys[0] - prev.ys[-1] < 8 * sp and \
            (st.clef == "F" or (st.clef == "G" and _joined(prev, st) and prev.system not in {staves[j].system for j in lower_g}
                                and i - 1 not in lower_g))
        if pair and st.clef == "G":
            lower_g.add(i)
        if not pair:
            sysi += 1
        st.system = sysi
    rh = [i for i, st in enumerate(staves) if st.clef == "G" and i not in lower_g]
    if not rh:
        raise VectorError("pas de portee en cle de sol")

    stems = [r for r in rects if 0.2 < r["width"] < 1.0 and r["height"] > 2 * sp]
    beams, repeat_dots, tie_curves, stubs = [], [], [], []

    def _is_beam_stub(cv) -> bool:
        """Demi-ligature (double croche rattachee a une hampe) : petit polygone colle a une hampe, vers la pointe de la hampe."""
        for s_ in stems:
            if (abs(s_["x0"] - cv["x1"]) < 1.2 or abs(s_["x0"] - cv["x0"]) < 1.2 or abs(s_["x1"] - cv["x1"]) < 1.2) \
                    and s_["top"] - 3.5 <= cv["bottom"] and cv["top"] <= s_["bottom"] + 3.5 \
                    and (min(abs(cv["top"] - s_["top"]), abs(cv["bottom"] - s_["bottom"]), abs(cv["top"] - s_["bottom"]),
                             abs(cv["bottom"] - s_["top"])) < 0.9 * sp * 1.6):
                return cv["x1"] - cv["x0"] > 0.45 * sp
        return False

    for cv in curves:
        w, h = cv["x1"] - cv["x0"], cv["bottom"] - cv["top"]
        if w < 4 and h < 4 and not _is_beam_stub(cv):
            repeat_dots.append(cv)
        elif w < 2 * sp and h < 3 * sp and w >= 0.45 * sp and cv.get("fill", True) and _is_beam_stub(cv):
            stubs.append(cv)
        elif w > 2 * sp and h < 0.6 * sp and cv.get("fill", True):
            tie_curves.append(cv)                              # liaison dessinee en courbe fine (Maestro)
        elif w > 2 * sp and h < 3 * sp and cv.get("fill", True):
            beams.append(cv)
    # ligatures dessinees en rectangles epais (Maestro) : `rects` plats et larges
    beams += [r for r in pg.rects if r["width"] > 2 * sp and 0.15 * sp < r["height"] < 0.9 * sp]
    # ligatures dessinees en traits epais (certains logiciels) : lignes de forte epaisseur, a peu pres horizontales
    for l in pg.lines:
        lw = l.get("linewidth") or 0.0
        if 0.3 * sp < lw < 0.9 * sp and l["x1"] - l["x0"] > 0.45 * sp and l["bottom"] - l["top"] < 3 * sp:
            d = {"x0": l["x0"], "x1": l["x1"], "top": l["top"] - lw / 2, "bottom": l["bottom"] + lw / 2, "tol": 3.0}
            if d["x1"] - d["x0"] > 2 * sp:
                beams.append(d)
            elif _is_beam_stub(d):
                stubs.append(d)
    ties_boxes = _tiny_clusters(rects, sp)

    heads: List[Head] = []
    rests: List[Rest] = []
    accs: List[Tuple[float, float, int, int, float]] = []
    # lignes supplementaires (petits traits horizontaux) : elles disent a quelle portee appartient une note hors portee
    ledgers = [(l["x0"], l["x1"], l["top"]) for l in pg.lines
               if abs(l["bottom"] - l["top"]) < 0.3 and 0.8 * sp < l["x1"] - l["x0"] < 3.5 * sp] + \
              [(r["x0"], r["x1"], (r["top"] + r["bottom"]) / 2) for r in pg.rects
               if r["height"] < 0.5 * sp and 0.8 * sp < r["width"] < 3.5 * sp]

    def _has_ledger(s_: Staff, cy: float, x: float) -> bool:
        y1 = s_.ys[0] - s_.sp if cy < s_.ys[0] else s_.ys[-1] + s_.sp           # 1re ligne supplementaire du cote de la note
        return any(lx0 - 1.5 <= x <= lx1 + 1.5 and abs(ly - y1) < 0.35 * s_.sp for lx0, lx1, ly in ledgers)

    def owner(cy: float, x: float) -> Optional[int]:
        """Portee la plus proche (en distance verticale au bord de portee) pour un glyphe donne ; pour une note hors
        portee, la portee dont la 1re ligne supplementaire passe sous la note l'emporte (piano : accord grave)."""
        cands = []
        for i, s_ in enumerate(staves):
            if not (s_.x0 - 5 <= x <= s_.x1 + 5):
                continue
            inside = s_.ys[0] <= cy <= s_.ys[-1]
            d = 0.0 if inside else min(abs(cy - s_.ys[0]), abs(cy - s_.ys[-1]))
            if d < 6 * sp:
                cands.append((d, i, inside))
        if not cands:
            return None
        if len(cands) > 1 and not any(c[2] for c in cands):
            with_ledger = [c for c in cands if _has_ledger(staves[c[1]], cy, x)]
            if with_ledger:
                cands = with_ledger
        return min(cands)[1]

    for si in rh:
        st = staves[si]
        for c in mchars:
            cy = pr.cy(c)
            if owner(cy, c["x0"]) != si:
                continue
            t = c["text"]
            if t in pr.head or t in pr.head_open:
                heads.append(Head(c["x0"], c["x1"], cy, si, "black" if t in pr.head else "open", size=c["size"]))
            elif t in pr.rest_quarter:
                rests.append(Rest(c["x0"], si, Fraction(1), x1=c["x1"]))
            elif t in pr.rest_other:
                rests.append(Rest(c["x0"], si, pr.rest_other[t], x1=c["x1"], whole=t in pr.whole_rest))
            elif t in (pr.sharp, pr.flat, pr.natural) and c["x0"] > st.x0 + 45:
                accs.append((c["x0"], cy, si, {pr.sharp: 1, pr.flat: -1, pr.natural: 0}[t], c["size"]))

    # --- notes d'ornement (appoggiatures, petites notes) : police nettement plus petite que celle des notes normales ;
    # elles n'ont pas de duree propre : on les ecarte (et leurs alterations) pour ne pas fausser les mesures.
    grace_n = 0
    if heads:
        ref = sorted(h.size for h in heads)[len(heads) // 2]
        small = [h for h in heads if h.size < 0.8 * ref]
        if small and len(small) < len(heads):
            grace_n = len(small)
            heads = [h for h in heads if h.size >= 0.8 * ref]
            accs = [a for a in accs if a[4] >= 0.8 * ref * 0.95]
            stems = [r for r in stems if not any(abs(r["x0"] - g.x0) < 1.7 and r["top"] - 1.5 <= g.cy <= r["bottom"] + 1.5
                                                 and (r["bottom"] - r["top"]) < 3.2 * sp for g in small)]

    _tag_triplets(pg, heads, sp)

    # --- signature rythmique et armure (portee RH de tete)
    st0 = staves[rh[0]]
    digs = sorted((c for c in mchars if pr.digit(c) is not None and st0.x0 < c["x0"] < st0.x0 + 60
                   and st0.ys[0] - 15 < pr.cy(c) < st0.ys[-1] + 15 and c["size"] > 0.9 * max(x["size"] for x in mchars)),
                  key=lambda c: c["top"])
    time_sig = f"{pr.digit(digs[0])}/{pr.digit(digs[-1])}" if len(digs) >= 2 else None
    if time_sig is None and (pr.time_common or pr.time_cut):
        top_size = max(x["size"] for x in mchars)
        sym = [c for c in mchars if (c["text"] in pr.time_common or c["text"] in pr.time_cut)
               and st0.x0 < c["x0"] < st0.x0 + 70 and st0.ys[0] - 5 < pr.cy(c) < st0.ys[-1] + 5
               and c["size"] > 0.7 * top_size]
        if sym:
            c0 = min(sym, key=lambda c: c["x0"])
            time_sig = "2/2" if c0["text"] in pr.time_cut else "4/4"
            digs = [c0]
    sig_x = max([c["x1"] for c in digs] or [st0.x0 + 30])
    key_sharps = sum(1 for c in mchars if c["text"] == pr.sharp and st0.x0 + 20 < c["x0"] < sig_x - 1
                     and st0.ys[0] - 10 < pr.cy(c) < st0.ys[-1] + 10)
    key_flats = sum(1 for c in mchars if c["text"] == pr.flat and st0.x0 + 20 < c["x0"] < sig_x - 1
                    and st0.ys[0] - 10 < pr.cy(c) < st0.ys[-1] + 10)

    if time_sig:
        _n, _d = (int(x) for x in time_sig.split("/"))
        for r in rests:
            if r.whole:
                r.dur = Fraction(_n * 4, _d)

    # --- attributs des tetes : hauteur, hampe, crochets, ligatures, points
    flags = [c for c in mchars if c["text"] in pr.flags]
    dots = [c for c in mchars if c["text"] == pr.dot]
    # points de reprise : deux points superposes, colles a une barre -> pas des points d'augmentation
    if pr.repeat_dot:
        for d in [c for c in mchars if c["text"] == pr.repeat_dot]:
            repeat_dots.append({"x0": d["x0"], "x1": d["x1"], "top": pr.cy(d), "bottom": pr.cy(d)})
    elif pr.flag_mode == "stem":
        pair_ids = set()
        for i, d1 in enumerate(dots):
            for j, d2 in enumerate(dots):
                if i < j and abs(d1["x0"] - d2["x0"]) < 0.6 and 0.6 * sp < abs(pr.cy(d1) - pr.cy(d2)) < 1.5 * sp:
                    pair_ids.update((i, j))
        for k in sorted(pair_ids):
            d = dots[k]
            repeat_dots.append({"x0": d["x0"], "x1": d["x1"], "top": pr.cy(d), "bottom": pr.cy(d)})
        dots = [d for k, d in enumerate(dots) if k not in pair_ids]
    for h in heads:
        st = staves[h.staff]
        h.dia = 38 - round((h.cy - st.ys[0]) / (st.sp / 2))                 # F5 = 38 (ligne du haut)
        stem = next((s for s in stems if (abs(s["x0"] - h.x0) < 1.7 or abs(s["x0"] - (h.x1 - 0.6)) < 1.7)
                     and s["top"] - 1.5 <= h.cy <= s["bottom"] + 1.5), None)
        h.has_stem = stem is not None
        if pr.flag_mode == "stem":
            h.flags = 0 if stem is None else sum(
                pr.flag_weight.get(f["text"], 1) for f in flags
                if abs(f["x0"] - stem["x0"]) < 2.5 and (stem["top"] - 2 <= pr.cy(f) <= stem["bottom"] + 2
                                                         or (f["top"] <= stem["bottom"] and f["bottom"] >= stem["top"] - 2
                                                             and abs(f["x0"] - stem["x0"]) < 1.2)))
        else:
            h.flags = sum(1 for f in flags if abs((f["top"] + 30) - h.cy) < 6 * sp and
                          min((hh for hh in heads if hh.staff == h.staff and abs(hh.cy - h.cy) < 8 * sp),
                              key=lambda hh: abs(hh.x0 - f["x0"])) is h and abs(f["x0"] - h.x0) < 9)
        if stem is not None:
            tips = (stem["top"], stem["bottom"])
            h.beams = sum(1 for b in beams if b["x0"] - 1 <= stem["x0"] <= b["x1"] + 1 and
                          any(b["top"] - b.get("tol", 2.0) <= t <= b["bottom"] + b.get("tol", 2.0) for t in tips))
            h.beams += sum(1 for b in stubs if b["x0"] - 1.2 <= stem["x0"] <= b["x1"] + 1.2 and
                           any(b["top"] - 3.5 <= t <= b["bottom"] + 3.5 for t in tips))
        # un point appartient a la tete la plus proche a sa gauche (sur la meme hauteur) : sans cela, le point de la note
        # suivante serait aussi compte pour la note qui precede quand elles sont rapprochees (double croche + croche pointee)
        def _owns(d, h=h, st=st) -> bool:
            if not (0 < d["x0"] - h.x1 < 10 and abs(pr.cy(d) - h.cy) < st.sp * 0.9):
                return False
            rivals = [o for o in heads if o is not h and o.staff == h.staff and o.x1 < d["x0"]
                      and 0 < d["x0"] - o.x1 < d["x0"] - h.x1 and abs(pr.cy(d) - o.cy) < st.sp * 0.9]
            return not rivals
        h.dots = sum(1 for d in dots if _owns(d))
    for r in rests:
        st = staves[r.staff]
        if pr.flag_mode == "stem":
            if any(-1 < d["x0"] - r.x1 < 8 and st.ys[0] < pr.cy(d) < st.ys[-1] for d in dots):
                r.dur = r.dur * Fraction(3, 2)
        elif any(0 < d["x0"] - (r.x0 + 6) < 12 and st.ys[0] < pr.cy(d) < st.ys[-1] for d in dots):
            r.dur = Fraction(3, 2)
    for x, cy, si, alt, _sz in accs:
        cands = [h for h in heads if h.staff == si and 0 < h.x0 - x < 14 and abs(h.cy - cy) < st0.sp * 1.2]
        if cands:
            min(cands, key=lambda h: h.x0 - x).alter = alt
    # liaisons de prolongation
    hs = sorted(heads, key=lambda h: (h.staff, h.x0))
    ties_boxes = list(ties_boxes) + [(c["x0"], c["x1"], c["top"], c["bottom"]) for c in tie_curves]
    for (bx0, bx1, by0, by1) in ties_boxes:
        a = [h for h in hs if h.x1 <= bx0 + 5 and bx0 - h.x1 < 10 and abs(h.cy - (by0 + by1) / 2) < 3 * sp]
        b = [h for h in hs if h.x0 >= bx1 - 5 and h.x0 - bx1 < 10 and abs(h.cy - (by0 + by1) / 2) < 3 * sp]
        if a and b:
            ha, hb = max(a, key=lambda h: h.x1), min(b, key=lambda h: h.x0)
            if ha.dia == hb.dia and ha.staff == hb.staff:
                ha.tie_next = hb.tie_prev = True

    # --- mesures : cellules entre barres de mesure (par portee RH)
    measures: List[dict] = []
    for si in rh:
        st = staves[si]
        head_xs = [h.x0 for h in heads if h.staff == si]
        h_st = st.ys[-1] - st.ys[0]
        raw = []
        for r in rects:
            if (0.3 < r["width"] < 3.5 and r["height"] >= h_st - 1.0 and abs(r["top"] - st.ys[0]) < 0.8
                    and st.x0 - 3 <= r["x0"] <= st.x1 + 3 and not any(abs(r["x0"] - x) < 1.3 for x in head_xs)):
                raw.append((round(r["x0"], 1), r["width"]))
        raw = sorted(set(raw))
        edges: List[Tuple[float, float]] = []                  # (x debut, x fin) d'une barre simple ou double
        for x, w in raw:
            if edges and x - edges[-1][1] < 6:
                edges[-1] = (edges[-1][0], x + w)
            else:
                edges.append((x, x + w))
        # 1re mesure d'un systeme : pas de barre a gauche (cle + armure + chiffrage) -> barre virtuelle en fin d'en-tete
        first_x = min([h.x0 for h in heads if h.staff == si] + [r.x0 for r in rests if r.staff == si] or [1e9])
        hdr = [c["x1"] for c in mchars if st.x0 - 2 <= c["x0"] < first_x - 1 and c["x0"] < st.x0 + 80
               and (c["text"] in (pr.clef_g, pr.clef_f, pr.sharp, pr.flat, pr.natural, *pr.time_common, *pr.time_cut)
                    or pr.digit(c) is not None)
               and st.ys[0] - 3 * sp < pr.cy(c) < st.ys[-1] + 3 * sp]
        hdr_x = max(hdr or [st.x0])
        if edges and first_x < edges[0][0] and (not edges or edges[0][0] - hdr_x > 3):
            edges.insert(0, (hdr_x, hdr_x))
        for i in range(len(edges) - 1):
            a, b = edges[i], edges[i + 1]
            left, right = a[1], b[0]
            content = [h for h in heads if h.staff == si and left - 1 <= h.x0 <= right + 1] + \
                      [r for r in rests if r.staff == si and left - 1 <= r.x0 <= right + 1]
            if (right - left) < 12 * sp and not content:
                continue                                       # zone de cle / armure / chiffrage
            rs = any(0 < cv["x0"] - a[1] < 14 and st.ys[0] < cv["top"] < st.ys[-1] for cv in repeat_dots)
            re_ = any(0 < b[0] - cv["x1"] < 14 and st.ys[0] < cv["top"] < st.ys[-1] for cv in repeat_dots)
            measures.append({"staff": si, "system": st.system, "left": left, "right": right,
                             "rep_start": rs, "rep_end": re_, "empty": not content})
    measures.sort(key=lambda m: (m["system"], m["left"]))
    for mi, m in enumerate(measures):
        for h in heads:
            if h.staff == m["staff"] and m["left"] - 1 <= h.x0 <= m["right"] + 1:
                h.measure = mi
        for r in rests:
            if r.staff == m["staff"] and m["left"] - 1 <= r.x0 <= m["right"] + 1:
                r.measure = mi
    if pr.flag_mode == "stem":                        # profils recents : accords et voltas en texte ordinaire
        chords = _chords_text(pg, pr, mchars, staves, rh, measures, sp)
        voltas = _voltas_text(pg, pr, mchars, staves, rh, measures, sp)
    else:
        chords = _chords(pg, staves, rh, measures, sp)
        voltas = _voltas(pg, pr, mchars, staves, rh, measures, sp)
    return {"profile": pr.name, "staves": staves, "heads": heads, "rests": rests, "measures": measures,
            "time_sig": time_sig, "sharps": key_sharps, "flats": key_flats, "chords": chords, "voltas": voltas,
            "sp": sp, "grace": grace_n}


def _tag_triplets(pg, heads: list, sp: float) -> None:
    """Chiffre « 3 » en italique (police de texte) pose pres d'un groupe lie : les 3 notes les plus proches de son centre
    (celle du milieu = la plus proche en x, plus ses voisines immediates sur la meme portee) deviennent un triolet."""
    digits = [c for c in pg.chars if c["text"] == "3" and "italic" in (c.get("fontname") or "").lower()
              and c["size"] < 10]
    for d in digits:
        dx, dy = (d["x0"] + d["x1"]) / 2, (d["top"] + d["bottom"]) / 2
        near = [h for h in heads if abs(h.cy - dy) < 7 * sp and abs((h.x0 + h.x1) / 2 - dx) < 3.0 * sp * 4]
        if len(near) < 3:
            continue
        mid = min(near, key=lambda h: abs((h.x0 + h.x1) / 2 - dx))
        same = sorted((h for h in heads if h.staff == mid.staff and h.measure == mid.measure), key=lambda h: h.x0)
        if mid not in same:
            continue
        i = same.index(mid)
        trio = same[max(0, i - 1):i + 2] if 0 < i < len(same) - 1 else same[i:i + 3] if i == 0 else same[i - 2:i + 1]
        if len(trio) == 3 and trio[-1].x1 - trio[0].x0 < 12 * sp:
            for h in trio:
                h.tuplet = 3


def _text_chars(pg, mchars):
    ids = {id(c) for c in mchars}
    return [c for c in pg.chars if id(c) not in ids and c["text"].strip()]


def _boxes(pg, sp):
    """Cadres des lettres de repere (A, B...) : petits rectangles / courbes carres."""
    out = []
    for r in list(pg.rects) + list(pg.curves):
        w, h = r["x1"] - r["x0"], r["bottom"] - r["top"]
        if 0.8 * sp < w < 5 * sp and 0.8 * sp < h < 5 * sp and abs(w - h) < 0.35 * max(w, h):
            out.append(r)
    return out


def _chords_text(pg, pr: Profile, mchars, staves, rh, measures, sp) -> List[Tuple[int, float, str]]:
    """Accords ecrits en texte (toute langue) : on regroupe les caracteres voisins puis on lit le nom (chordnames)."""
    from .chordnames import parse_chord_name
    chars = sorted(_text_chars(pg, mchars), key=lambda c: (round(c["top"] / 4), c["x0"]))
    boxes = _boxes(pg, sp)
    toks, cur = [], []
    for c in sorted(chars, key=lambda c: (round(c["bottom"]), c["x0"])):
        if cur and abs(c["bottom"] - cur[-1]["bottom"]) < 3.5 and -0.8 <= c["x0"] - cur[-1]["x1"] < 2.6:
            cur.append(c)
        else:
            if cur:
                toks.append(cur)
            cur = [c]
    if cur:
        toks.append(cur)
    out = []
    for tk in toks:
        text = "".join(c["text"] for c in tk)
        x0, x1 = tk[0]["x0"], tk[-1]["x1"]
        top, bot = min(c["top"] for c in tk), max(c["bottom"] for c in tk)
        fonts = " ".join((c.get("fontname") or "").lower() for c in tk)
        if "bold" in fonts or not 6 <= tk[0]["size"] <= 16:
            continue
        if any(b["x0"] - 2 <= x0 and x1 <= b["x1"] + 2 and b["top"] - 2 <= top and bot <= b["bottom"] + 2 for b in boxes):
            continue
        fig = parse_chord_name(text)
        if fig is None:
            continue
        for si in rh:
            st = staves[si]
            if not (st.ys[0] - 14 * sp < top and bot < st.ys[0] + 0.5 * sp and st.x0 - 5 < x0 < st.x1):
                continue
            mi = next((k for k, m in enumerate(measures) if m["staff"] == si and m["left"] - 4 <= x0 <= m["right"]), None)
            if mi is not None:
                out.append((mi, x0, fig))
            break
    return sorted(out, key=lambda t: (t[0], t[1]))


def _voltas_text(pg, pr: Profile, mchars, staves, rh, measures, sp) -> List[Tuple[int, int, int]]:
    """Voltas dont le numero est un mot ('1.', '2.') au-dessus d'un crochet : (numero, mesure debut, mesure fin)."""
    out = []
    words = pg.extract_words(extra_attrs=["size", "fontname"])
    for w in words:
        if not re.fullmatch(r"\d\.", w["text"]) or w["size"] > 12 or "bold" in w["fontname"].lower():
            continue
        for si in rh:
            st = staves[si]
            if not (st.ys[0] - 14 * sp < w["top"] and w["bottom"] < st.ys[0] + 0.5 * sp and st.x0 - 3 < w["x0"] < st.x1):
                continue
            first = next((k for k, m in enumerate(measures) if m["staff"] == si and m["left"] - 6 <= w["x0"] <= m["right"]), None)
            if first is None:
                break
            last = first
            for k in range(first, len(measures)):
                if measures[k]["staff"] != si:
                    break
                last = k
                if measures[k]["rep_end"]:
                    break
            out.append((int(w["text"][0]), first, last))
            break
    return sorted(set(out), key=lambda t: t[1])


def _chords(pg, staves, rh, measures, sp) -> List[Tuple[int, float, str]]:
    """(mesure, x, figure) : une lettre A-G de grande taille suivie de petits caracteres (m, 7, 9, Maj7...)."""
    chars = sorted((c for c in pg.chars if c["text"].strip() and "toccata" not in (c.get("fontname") or "").lower()),
                   key=lambda c: c["x0"])
    out = []
    for r in chars:
        if r["text"] not in "ABCDEFG" or r["size"] < 15:
            continue
        for si in rh:
            st = staves[si]
            if not (st.ys[0] - 14 * sp < r["top"] and r["bottom"] < st.ys[0] + 0.5 * sp and st.x0 - 5 < r["x0"] < st.x1):
                continue
            mi = next((k for k, m in enumerate(measures) if m["staff"] == si and m["left"] - 4 <= r["x0"] <= m["right"]), None)
            if mi is None:
                break
            fig, x_end = r["text"], r["x1"]
            for c in chars:
                if c["x0"] >= x_end - 0.5 and c["x0"] - x_end < 6 and c["size"] < 16 and abs(c["top"] - r["top"]) < 14 \
                        and c["top"] >= r["top"] - 1 and c["text"] not in " ":
                    fig += c["text"]
                    x_end = c["x1"]
            out.append((mi, r["x0"], fig))
            break
    return sorted(out, key=lambda t: (t[0], t[1]))


def _voltas(pg, pr: Profile, mchars, staves, rh, measures, sp) -> List[Tuple[int, int, int]]:
    """(numero, mesure debut, mesure fin) : chiffre de volta au-dessus d'une portee RH."""
    out = []
    for c in mchars:
        if c["text"] not in "123" or c["size"] < 40 or c["x0"] > pg.width - 5:
            continue
        if not any(d["text"] == pr.dot and -1 < d["x0"] - c["x1"] < 6 and abs(d["top"] - c["top"]) < 3 for d in mchars):
            continue                                     # un numero de volta est toujours suivi d'un point
        for si in rh:
            st = staves[si]
            cy = c["top"] + 30
            if st.ys[0] - 14 * sp < cy < st.ys[0] + 0.5 * sp and st.x0 < c["x0"] < st.x1:
                first = next((k for k, m in enumerate(measures) if m["staff"] == si and m["left"] - 4 <= c["x0"] <= m["right"]), None)
                if first is None:
                    break
                last = first
                for k in range(first, len(measures)):
                    if measures[k]["staff"] != si:
                        break
                    last = k
                    if measures[k]["rep_end"]:
                        break
                out.append((int(c["text"]), first, last))
                break
    return sorted(set(out), key=lambda t: t[1])


# ---------------------------------------------------------------------------
def _beat_value(h: Head) -> Fraction:
    if h.kind == "open":
        base = Fraction(2) if h.has_stem else Fraction(4)
    else:
        n = max(h.flags, h.beams)
        base = Fraction(1, 2 ** n) if n else Fraction(1)
    return base * (Fraction(3, 2) if h.dots else 1) * (Fraction(2, 3) if h.tuplet == 3 else 1)


def _to_figure(fig: str) -> str:
    f = fig.replace("Maj", "maj").replace("M", "maj") if "Maj" in fig else fig
    return re.sub(r"^([A-G][#b]?)-", r"\1m", f)


def to_musicxml(info: dict, dest: Path, meta: Optional[dict] = None) -> Path:
    """Ecrit un MusicXML (main droite + symboles d'accords, reprises, voltas) depuis la lecture vectorielle."""
    import music21 as m21
    heads, rests, measures = info["heads"], info["rests"], info["measures"]
    sharps, flats = info["sharps"], info["flats"]
    key_alter = {}
    for k in range(sharps):
        key_alter[_SHARP_ORDER[k]] = 1
    for k in range(flats):
        key_alter[_FLAT_ORDER[k]] = -1
    sc = m21.stream.Score()
    meta = meta or {}
    sc.metadata = m21.metadata.Metadata(title=meta.get("title") or "", composer=meta.get("composer") or "")
    part = m21.stream.Part()
    mobjs, onsets = [], []
    for mi, m in enumerate(measures):
        ms = m21.stream.Measure(number=mi + 1)
        if mi == 0:
            ms.insert(0, m21.meter.TimeSignature(info["time_sig"] or "4/4"))
            ms.insert(0, m21.key.KeySignature(sharps - flats))
        items = [(h.x0, "h", h) for h in heads if h.measure == mi] + [(r.x0, "r", r) for r in rests if r.measure == mi]
        items.sort(key=lambda t: t[0])
        grouped: List[list] = []
        for x, kind, obj in items:
            if grouped and kind == "h" and grouped[-1][1] == "h" and abs(grouped[-1][0] - x) < 1.2:
                grouped[-1][2].append(obj)
            else:
                grouped.append([x, kind, [obj]])
        acc: Dict[int, int] = {}
        off = Fraction(0)
        xs = []
        for x, kind, objs in grouped:
            xs.append((x, off))
            if kind == "r":
                n = m21.note.Rest()
                dur = objs[0].dur
            else:
                pitches = []
                for h in sorted(objs, key=lambda h: -h.dia):
                    if h.alter is not None:
                        acc[h.dia] = h.alter
                    pitches.append(_diatonic_to_midi(h.dia, acc.get(h.dia, key_alter.get(h.dia % 7, 0))))
                dur = max(_beat_value(h) for h in objs)
                n = m21.note.Note(pitches[0]) if len(pitches) == 1 else m21.chord.Chord(pitches)
                h0 = objs[0]
                if h0.tie_next and h0.tie_prev:
                    n.tie = m21.tie.Tie("continue")
                elif h0.tie_next:
                    n.tie = m21.tie.Tie("start")
                elif h0.tie_prev:
                    n.tie = m21.tie.Tie("stop")
            n.quarterLength = float(dur)
            ms.insert(float(off), n)
            off += dur
        if not grouped and m.get("empty"):
            r = m21.note.Rest()
            r.quarterLength = 4.0
            ms.insert(0, r)
        mobjs.append(ms)
        onsets.append(xs)
    for mi, x, fig in info["chords"]:
        try:
            cs = m21.harmony.ChordSymbol(_to_figure(fig))
        except Exception as exc:
            diag.swallowed("pdfvec.to_musicxml", exc)
            continue
        off = next((float(o) for xx, o in onsets[mi] if xx >= x - 6), 0.0)
        mobjs[mi].insert(off, cs)
    for mi, m in enumerate(measures):
        if m["rep_start"]:
            mobjs[mi].leftBarline = m21.bar.Repeat(direction="start")
        if m["rep_end"]:
            mobjs[mi].rightBarline = m21.bar.Repeat(direction="end", times=2)
    for num, a, b in info["voltas"]:
        rb = m21.spanner.RepeatBracket(number=num)
        rb.addSpannedElements([mobjs[k] for k in range(a, b + 1)])
        part.insert(0, rb)
    for ms in mobjs:
        part.append(ms)
    sc.insert(0, part)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sc.write("musicxml", fp=str(dest))
    return dest


def try_convert(pdf: str | Path, dest: Path, meta: Optional[dict] = None) -> Tuple[Optional[Path], str]:
    """Lecture vectorielle d'un PDF. Retourne (chemin du MusicXML ou None, message)."""
    pdf = Path(pdf)
    try:
        prof = detect_profile(pdf)
    except VectorError as e:
        return None, f"lecture vectorielle desactivee : {e}"
    if prof is None:
        return None, "pas de police musicale connue dans ce PDF"
    try:
        info = read_pdf(pdf, prof)
    except Exception as e:  # noqa: BLE001
        return None, f"lecture vectorielle impossible ({e})"
    ms = info["measures"]
    if len(ms) < 2 or not info["heads"]:
        return None, "lecture vectorielle : aucune note trouvee"
    num, den = (int(x) for x in (info["time_sig"] or "4/4").split("/"))
    nominal = Fraction(num * 4, den)
    ok = 0
    body = ms[1:-1] or ms
    for mi in range(len(ms)):
        if ms[mi] not in body:
            continue
        tot = sum((_beat_value(h) for h in info["heads"] if h.measure == mi), Fraction(0)) + \
            sum((r.dur for r in info["rests"] if r.measure == mi), Fraction(0))
        ok += tot == nominal or (ms[mi].get("empty") and tot == 0)
    if ok < 0.9 * len(body):
        return None, f"lecture vectorielle incoherente ({ok}/{len(body)} mesures de bonne duree)"
    to_musicxml(info, dest, meta)
    extra = (f", {info['pages']} pages" if info.get("pages", 1) > 1 else "") + \
            (f", {info['grace']} note(s) d'ornement ignoree(s)" if info.get("grace") else "")
    return dest, (f"lecture vectorielle du PDF (police {prof.name}) : {len(ms)} mesures, "
                  f"{len(info['heads'])} notes, {len(info['chords'])} accords{extra}")
