"""Detection (et recuperation) des systemes que l'OMR a laisses de cote.

Audiveris ecarte parfois un systeme entier (typiquement un dernier systeme qui ne contient qu'une mesure). Le fichier `.omr`
qu'il ecrit donne la position de chaque systeme qu'il a retenu ; on la compare aux systemes retrouves dans les pixels de la
page. Un systeme de l'image sans correspondant est « perdu ». Pour le recuperer, on recompose une image : un systeme de
reference (avec son en-tete cle / armure / chiffrage) au-dessus du systeme perdu, qu'on relit avec Audiveris ; les mesures
lues sous le systeme de reference sont inserees a la bonne place dans le MusicXML.

Meme principe pour une mesure perdue EN DEBUT de systeme (ex. un soupir avant la reprise, que l'OMR confond avec l'en-tete) :
on relit seule la bande « en-tete + mesure perdue » sous un systeme de reference.

L'insertion se fait directement dans le MusicXML (XML pur) : music21 n'est PAS utilise pour ecrire, car sa reecriture deforme
certaines notes pointees (constate : 1,5 + 1,5 + 1,5 + 1,5 devient 1,5 + 2 + 1,5 + 1 + 1,5).
"""
from __future__ import annotations

import copy
import re
import zipfile
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import List, Optional, Tuple
from xml.etree import ElementTree as ET

from defusedxml import ElementTree as SafeET  # tout ce qui LIT un fichier passe par SafeET

from . import diag


@dataclass
class OmrSystem:
    y0: float                                   # ordonnee de la 1re ligne de la 1re portee (repere de l'image preparee)
    stacks: List[Tuple[float, float]] = field(default_factory=list)       # (gauche, droite) de chaque mesure
    header_stop: float = 0.0                    # fin de l'en-tete lu (cle, armure) de la 1re portee


@dataclass
class FixResult:
    xml: Path                                   # MusicXML corrige
    lost: List[Tuple[int, int]]                 # (index de systeme perdu, nombre de mesures recuperees)
    messages: List[str] = field(default_factory=list)
    leading: List[Tuple[int, int]] = field(default_factory=list)   # (index de systeme, nb de mesures perdues AU DEBUT)


def find_omr_file(xml: Path) -> Optional[Path]:
    for p in sorted(Path(xml).parent.glob("*.omr")):
        return p
    return None


def parse_omr(omr: Path) -> Optional[Tuple[List[OmrSystem], float]]:
    """(systemes retenus par Audiveris, largeur de l'image traitee) ou None."""
    try:
        with zipfile.ZipFile(omr) as z:
            name = next(n for n in z.namelist() if re.fullmatch(r"sheet#\d+/sheet#\d+\.xml", n))
            root = SafeET.fromstring(z.read(name))
        pic = root.find(".//picture")
        width = float(pic.get("width")) if pic is not None else 0.0
        systems: List[OmrSystem] = []
        for sy in root.iter("system"):
            pt = sy.find(".//staff/lines/line/point")
            if pt is None:
                continue
            stacks = [(float(s.get("left")), float(s.get("right"))) for s in sy.iter("stack")]
            hd = sy.find(".//staff/header")
            systems.append(OmrSystem(float(pt.get("y")), stacks,
                                     float(hd.get("stop")) if hd is not None and hd.get("stop") else 0.0))
        return (systems, width) if systems else None
    except Exception as exc:
        diag.swallowed("omrfix.parse_omr", exc)
        return None


def lost_systems(omr_systems: List[OmrSystem], omr_width: float, geo, image_width: float) -> List[int]:
    """Indices (dans geo.systems) des systemes de l'image sans systeme correspondant dans l'OMR."""
    ratio = omr_width / image_width if image_width else 1.0
    lost = []
    for i, (y, sp, _a, _b, _iv) in enumerate(geo.systems):
        if not any(abs(s.y0 - y * ratio) < 1.5 * sp * ratio for s in omr_systems):
            lost.append(i)
    return lost


def leading_gaps(omr_systems: List[OmrSystem], geo, page, ratio: float = 1.0) -> List[Tuple[int, float, float]]:
    """Systemes dont la PREMIERE mesure a ete perdue par l'OMR (ex. une mesure de soupir avant la reprise) : le systeme est
    retenu, mais l'image a une barre apres des symboles (au-dela du chiffrage) que l'OMR n'a pas gardes.
    Retourne [(index du systeme, x de la barre, largeur du plus large symbole entre l'en-tete et la barre)]."""
    import numpy as np
    dark = np.asarray(page) < 140
    out: List[Tuple[int, float, float]] = []
    for i, (y, sp, x0, x1, _ivs) in enumerate(geo.systems):
        match = next((s for s in omr_systems if abs(s.y0 - y * ratio) < 1.5 * sp * ratio), None)
        bars = geo.bars[i] if i < len(geo.bars) else []
        if match is None or not match.stacks or not bars or not match.header_stop:
            continue
        b1 = bars[0] * ratio
        bounds = [v for st in match.stacks for v in st]
        if any(abs(b1 - v) < 1.5 * sp * ratio for v in bounds):
            continue                                        # la barre est une limite de mesure connue de l'OMR
        lo, hi = match.header_stop + 3.2 * sp * ratio, b1 - 0.5 * sp * ratio     # apres le chiffrage possible, avant la barre
        if hi - lo < 2 * sp * ratio or b1 > match.stacks[0][1] - 4 * sp * ratio:
            continue
        full = dark[int(y - 1.5 * sp):int(y + 5.5 * sp), :].sum(axis=0)
        base = float(np.median(full[int(x0):int(x1)]))
        ink = full > base + 3
        xb = int(b1 / ratio)
        left = right = xb                                    # largeur du bloc d'encre qui porte la barre
        while left > 0 and ink[left - 1]:
            left -= 1
        while right < len(ink) - 1 and ink[right + 1]:
            right += 1
        if right - left > 0.8 * sp:
            continue                                         # trop large : hampe + tete de note, pas une barre de mesure
        seg = ink[int(lo / ratio):int(hi / ratio)]
        widest, run = 0, 0
        for v in seg:                                        # plus large symbole : une tete de note fait ~1,3 interligne
            run = run + 1 if v else 0
            widest = max(widest, run)
        if int(seg.sum()) >= max(6, int(0.35 * sp)):         # des symboles (un soupir) entre l'en-tete et la barre
            out.append((i, b1 / ratio, float(widest)))
    return out


# --------------------------------------------------------------------------- insertion directe dans le MusicXML
def read_musicxml_tree(path: Path):
    """ElementTree d'un MusicXML, qu'il soit `.mxl` (zip) ou `.musicxml` / `.xml`."""
    path = Path(path)
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as z:
            inner = None
            if "META-INF/container.xml" in z.namelist():
                c = SafeET.fromstring(z.read("META-INF/container.xml"))
                rf = c.find(".//rootfile")
                inner = rf.get("full-path") if rf is not None else None
            inner = inner or next(n for n in z.namelist() if n.lower().endswith(".xml") and not n.startswith("META-INF"))
            return ET.ElementTree(SafeET.fromstring(z.read(inner)))
    return SafeET.parse(path)


def _first_divisions(root) -> int:
    d = root.find(".//attributes/divisions")
    return int(d.text) if d is not None and d.text else 1


def _scale_durations(elem, num: int, den: int = 1) -> None:
    """Multiplie toutes les durees (note, forward, backup) de `elem` par num/den ; refuse un resultat non entier."""
    for d in elem.iter("duration"):
        v = int(d.text) * num
        if v % den:
            raise ValueError("unites de duree incompatibles")
        d.text = str(v // den)


def _note_to_rest(note) -> None:
    for tag in ("pitch", "unpitched", "accidental", "stem", "notehead", "beam", "notations", "tie", "lyric"):
        for e in note.findall(tag):
            note.remove(e)
    note.insert(1 if note.find("grace") is not None or note.find("chord") is not None else 0, ET.Element("rest"))


def insert_measures_xml(main_root, comp_root, n_ref: int, count: int, pos: int, *, as_rests: bool, first: bool) -> int:
    """Insere `count` mesures de `comp_root` (a partir de la mesure n_ref de chaque partie) avant la mesure `pos` de chaque
    partie de `main_root`. Convertit les unites de duree, retire mises en page et attributs, et (en tete de piece) reporte les
    attributs de la 1re mesure (+ le chiffrage lu dans la bande). Retourne le nombre de mesures inserees."""
    main_parts, comp_parts = main_root.findall("part"), comp_root.findall("part")
    if len(main_parts) != len(comp_parts):
        raise ValueError("nombre de parties different")
    md, cd = _first_divisions(main_root), _first_divisions(comp_root)
    up, down = 1, 1                                              # duree inseree x up / down pour passer aux unites du principal
    if md % cd == 0:
        up = md // cd
    elif cd % md == 0:
        down = cd // md                                          # la bande est plus fine : on tente de la ramener au principal
        try:
            for m in comp_parts[0].findall("measure")[n_ref:n_ref + count]:
                _scale_durations(copy.deepcopy(m), 1, down)
        except ValueError:                                       # non divisible : le principal passe a des unites plus fines
            down = 1
            _scale_durations(main_root, cd // md)
            for d in main_root.iter("divisions"):
                d.text = str(int(d.text) * (cd // md))
            md = cd
    else:
        l = md * cd // gcd(md, cd)
        _scale_durations(main_root, l // md)
        for d in main_root.iter("divisions"):
            d.text = str(int(d.text) * (l // md))
        up, md = l // cd, l
    n_done = 0
    for mp, cp in zip(main_parts, comp_parts):
        mmeasures, cmeasures = mp.findall("measure"), cp.findall("measure")
        new = [copy.deepcopy(m) for m in cmeasures[n_ref:n_ref + count]]
        n_done = len(new)
        for m in new:
            _scale_durations(m, up, down)
            for tag in ("print", "attributes"):
                for e in m.findall(tag):
                    m.remove(e)
            if as_rests:
                for note in m.findall("note"):
                    if note.find("rest") is None:
                        _note_to_rest(note)
        if first and new and mmeasures:                          # en tete : attributs de la 1re mesure + chiffrage de la bande
            attrs = mmeasures[0].find("attributes")
            attrs = copy.deepcopy(attrs) if attrs is not None else ET.Element("attributes")
            comp_time = next(iter(comp_root.iter("time")), None)
            if comp_time is not None and attrs.find("time") is None:
                anchor = attrs.find("key") if attrs.find("key") is not None else attrs.find("divisions")
                idx = list(attrs).index(anchor) + 1 if anchor is not None else 0
                attrs.insert(idx, copy.deepcopy(comp_time))
            new[0].insert(0, attrs)
        if pos < len(mmeasures):
            at = list(mp).index(mmeasures[pos])
        else:
            at = list(mp).index(mmeasures[-1]) + 1 if mmeasures else len(mp)
        for k, m in enumerate(new):
            mp.insert(at + k, m)
    for mp in main_parts:                                        # numerotation consecutive
        for k, m in enumerate(mp.findall("measure"), start=1):
            m.set("number", str(k))
    return n_done


# --------------------------------------------------------------------------- relecture par composite
def _band(page, geo, i, pad_top=6.0, pad_bot=3.0):
    y, sp = geo.systems[i][0], geo.systems[i][1]
    return page.crop((0, max(0, int(y - pad_top * sp)), page.width, int(geo.bottoms[i] + pad_bot * sp)))


def _extend_staff(strip, x0: float, full_width: int, sp: float):
    """Prolonge vers la droite les lignes de portee d'une bande trop courte (Audiveris ne voit pas une portee de ~300 px) :
    les lignes sont reperees dans la bande elle-meme (rangees presque entierement noires apres l'en-tete)."""
    import numpy as np
    from PIL import Image, ImageDraw
    a = np.asarray(strip) < 140
    lo = int(x0) + int(3 * sp)
    frac = a[:, lo:].mean(axis=1) if a.shape[1] > lo else a.mean(axis=1)
    rows = frac >= 0.8
    target = min(full_width, max(strip.width + int(40 * sp), int(2.2 * strip.width)))
    out = Image.new("L", (target, strip.height), 255)
    out.paste(strip, (0, 0))
    d = ImageDraw.Draw(out)
    y = 0
    while y < len(rows):
        if rows[y]:
            y2 = y
            while y2 + 1 < len(rows) and rows[y2 + 1]:
                y2 += 1
            d.rectangle([strip.width - 1, y, target, y2], fill=0)
            y = y2 + 1
        else:
            y += 1
    return out


def _recover_one(page, geo, ref: int, lost: int, work: Path, exe: str, crop_x: Optional[float] = None):
    """Relit le systeme `lost` (ou, avec `crop_x`, seulement son debut) sous le systeme de reference `ref`.
    Retourne (MusicXML du composite, indice de la 1re mesure du systeme relu, nombre de mesures a prendre) ou None."""
    import music21 as m21
    from PIL import Image

    from . import omr
    top, bot = _band(page, geo, ref), _band(page, geo, lost)
    sp = geo.systems[lost][1]
    if crop_x is not None:                                   # seulement le debut du systeme : en-tete + mesure perdue + sa barre
        bot = _extend_staff(bot.crop((0, 0, min(bot.width, int(crop_x + 1.5 * sp)), bot.height)), geo.systems[lost][2],
                            page.width, sp)
    comp = Image.new("L", (page.width, top.height + bot.height + int(sp)), 255)
    comp.paste(top, (0, 0))
    comp.paste(bot, (0, top.height + int(sp)))
    work.mkdir(parents=True, exist_ok=True)
    img = work / "composite.png"
    comp.save(img)
    xml = omr._run_audiveris(exe, img, work / "audiveris")
    score = m21.converter.parse(str(xml))                    # lecture seule : sert a compter les mesures
    parts = list(score.parts) if hasattr(score, "parts") else [score]     # Score, ou Part seule
    if not parts:
        return None
    first = list(parts[0].getElementsByClass(m21.stream.Measure))
    n_ref = next((k for k, ms in enumerate(first)
                  if k > 0 and any(getattr(sl, "isNew", False) for sl in ms.recurse().getElementsByClass(m21.layout.SystemLayout))),
                 None)
    if n_ref is None or n_ref >= len(first):
        return None
    count = 1 if crop_x is not None else len(first) - n_ref   # la prolongation vide ne doit pas ajouter de mesures
    return xml, n_ref, count


def recover_lost_systems(xml: Path, workdir: Path) -> Optional[FixResult]:
    """Si l'OMR a perdu des systemes ou la 1re mesure d'un systeme, les relit et retourne un MusicXML corrige ; sinon None."""
    from PIL import Image

    from . import chordocr, omr
    xml, workdir = Path(xml), Path(workdir)
    omr_file = find_omr_file(xml)
    pages = sorted((workdir / "pages").glob("*.png")) if (workdir / "pages").exists() else []
    exe = omr.find_audiveris()
    if omr_file is None or len(pages) != 1 or not exe:
        return None
    parsed = parse_omr(omr_file)
    if parsed is None:
        return None
    omr_systems, omr_w = parsed
    geo = chordocr._geo_image(pages[0])
    if geo is None or not geo.systems:
        return None
    Image.MAX_IMAGE_PIXELS = None
    page = Image.open(pages[0]).convert("L")
    ratio = omr_w / page.width
    lost = lost_systems(omr_systems, omr_w, geo, page.width)
    lead = leading_gaps(omr_systems, geo, page, ratio)
    if not lost and not lead:
        return None
    kept = [i for i in range(len(geo.systems)) if i not in lost]
    msgs: List[str] = []
    tree = read_musicxml_tree(xml)
    root = tree.getroot()
    # taches dans l'ordre de la page : (index du systeme, 'systeme' | 'debut', x de la barre, largeur du plus large symbole)
    tasks = sorted([(j, "systeme", None, 0.0) for j in lost] + [(j, "debut", bx, wd) for j, bx, wd in lead],
                   key=lambda t: (t[0], t[1] != "debut"))
    done: List[Tuple[int, int]] = []
    leading: List[Tuple[int, int]] = []
    inserted = 0
    for j, kind, bx, widest in tasks:
        h = geo.bottoms[j] - geo.systems[j][0]
        refs = [i for i in kept if i != j and abs((geo.bottoms[i] - geo.systems[i][0]) - h) < 0.1 * h]
        what = f"Systeme {j + 1} perdu par l'OMR" if kind == "systeme" else f"Premiere mesure du systeme {j + 1} perdue par l'OMR"
        if not refs:
            msgs.append(f"{what}, mais aucun systeme de meme forme n'a pu servir de modele.")
            continue
        got = _recover_one(page, geo, refs[0], j, workdir / f"recuperation_{j + 1}{'_debut' if kind == 'debut' else ''}", exe, bx)
        if not got:
            msgs.append(f"{what} et non recuperee (nouvelle lecture sans resultat).")
            continue
        comp_xml, n_ref, count = got
        as_rests = kind == "debut" and widest < 0.9 * geo.systems[j][1]   # symbole plus etroit qu'une tete de note : un soupir
        # position d'insertion = mesures des systemes de l'OMR situes au-dessus, + mesures deja inserees avant
        pos = sum(len(s.stacks) for s in omr_systems if s.y0 < geo.systems[j][0] * ratio) + inserted
        try:
            n = insert_measures_xml(root, read_musicxml_tree(comp_xml).getroot(), n_ref, count, pos,
                                    as_rests=as_rests, first=(pos == 0))
        except Exception as e:
            msgs.append(f"{what} : insertion impossible ({e}).")
            continue
        if as_rests:
            msgs.append(f"Mesure du debut du systeme {j + 1} : symbole sans tete de note, lu comme un soupir.")
        inserted += n
        (done if kind == "systeme" else leading).append((j, n))
        msgs.append(f"{what} : relu separement, {n} mesure(s) inseree(s) apres la mesure {pos} - a verifier.")
    if not done and not leading:
        return FixResult(xml, [], messages=msgs)
    out = workdir / f"{xml.stem}_recupere.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return FixResult(out, done, messages=msgs, leading=leading)


def omr_geometry(workdir: Path, recovered: List[Tuple[int, int]], leading: Optional[List[Tuple[int, int]]] = None):
    """Geometrie des mesures telle que l'OMR les a lues (fichier .omr), completee par les systemes recuperes.

    Retourne un objet `chordocr._Geo` construit sur l'image preparee (meme repere que l'OMR), ou None.
    """
    from PIL import Image

    from . import chordocr
    workdir = Path(workdir)
    pages = sorted((workdir / "pages").glob("*.png")) if (workdir / "pages").exists() else []
    omrs = sorted(workdir.rglob("*_p001.omr")) or sorted(workdir.rglob("*.omr"))
    if len(pages) != 1 or not omrs:
        return None
    parsed = parse_omr(omrs[0])
    geo = chordocr._geo_image(pages[0])
    if parsed is None or geo is None:
        return None
    omr_systems, omr_w = parsed
    Image.MAX_IMAGE_PIXELS = None
    page = Image.open(pages[0]).convert("L")
    ratio = omr_w / page.width
    rec = dict(recovered)
    lead = dict(leading or [])
    systems = []
    for i, (y, sp, a, b, ivs) in enumerate(geo.systems):
        match = next((s for s in omr_systems if abs(s.y0 - y * ratio) < 1.5 * sp * ratio), None)
        if match is not None:
            ivs2 = [(l / ratio, r / ratio) for l, r in match.stacks]
            if i in lead and ivs2 and i < len(geo.bars) and geo.bars[i]:   # mesure perdue en debut : la 1re pile est coupee a la barre
                bx = geo.bars[i][0]
                ivs2 = [(ivs2[0][0], bx), (bx, ivs2[0][1])] + ivs2[1:]
            systems.append((y, sp, a, b, ivs2))
        elif i in rec:                                       # systeme recupere : intervalles de l'image, ou decoupe egale
            n = rec[i]
            if len(ivs) != n:
                width = (b - a) / n
                ivs = [(a + k * width, a + (k + 1) * width) for k in range(n)]
            systems.append((y, sp, a, b, ivs))
    return chordocr._Geo(systems, geo.render, geo.bottoms)
