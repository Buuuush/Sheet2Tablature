"""Export TablEdit (.tef, format v3) pour accordeon diatonique Sol/Do - CALIBRE sur des captures de TablEdit.

Ce que TablEdit fait (lu sur les captures de calibrage fournies par l'utilisateur) :
  * corde 1 = ligne P (pousse), corde 3 = ligne T (tire), corde 6 (ou 5) = main gauche ; cordes 2 et 4 : rien ;
  * l'accordage du fichier est IGNORE ; la « case » est une hauteur : pousse = G3 (55) + case ; tire = A3 (57) + case ;
  * l'octet 2 de l'evenement choisit la rangee quand la note existe sur 2 rangees (0 -> rangee 1, 1 -> rangee 2) ;
  * main gauche : case 0..11 = basses C..B, case 12..23 = accords c..b ;
  * l'etiquette affichee vient de la table interne « Diatonic Accordion G/C » ; elle coincide avec la numerotation Loffet
    pour les rangees 1 et 2, pas pour la 3e rangee (alterations : TablEdit affiche « 0 », donc pas de bouton).
  * cases 25..48 (calibrage 2, captures de l'utilisateur) : seuls des boutons aigus existent - pousse : 28 -> 10, 29 -> 9',
    31 -> 11, 33 -> 10' ; tire : 26 -> 10' ; toutes les autres cases affichent « 0 » ; b2 n'y change rien ;
  * durees (calibrage 3) : codes « normaux » = 2 ronde, 3 blanche, 6 noire, 9 croche, 12 double, 15 triple, 18 quadruple ;
    codes pointes = 1 blanche pointee, 4 noire pointee, 7 croche pointee, 10, 13, 16 ; doublement pointees : 19 (blanche),
    22 (noire). C'est aussi ce que TablEdit ecrit lui-meme (Scottish...tef : 9, 12, 6).
Les tables ci-dessous (POUSSE / TIRE) sont la transcription de ces captures.
"""
from __future__ import annotations

import re
import struct
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

TICKS_PER_QUARTER = 16                      # 64 ticks pour une mesure de 4/4
VERSION_FORMAT = 10
# Enregistrement de piste ECRIT PAR TABLEDIT pour un accordeon (fichier « Scottish...tef » fourni) : accordage, programme MIDI 21
# (accordeon), volume, nom « Accordion ». L'accordage fixe la hauteur ENTENDUE : hauteur = 72 - valeur + 24 + case, ce qui donne
# pousse = Sol3 (55) + case, tire = La3 (57) + case, basses = Do2 (36) + case. Un accordage de guitare (ancienne version : 8, 13,
# 17, 22, 27, 32) faisait jouer la pousse 9 demi-tons trop haut et la tire 2 trop bas : melodie incoherente a l'ecoute.
TRACK_ACCORDION = bytes.fromhex("06000000630000001500000000000c0030770000290e272e3c3c0000000000004163636f7264696f6e004861726d6f6e6900")
TUNING = list(TRACK_ACCORDION[0x14:0x1A])   # [41, 14, 39, 46, 60, 60]
PITCH_SHIFT = 24                            # TablEdit ajoute 2 octaves a (72 - valeur)
MAX_FRET = 36                               # cases testees : 0..36 (au-dela, TablEdit n'affiche aucun bouton)
OPEN = [72 - v + PITCH_SHIFT for v in TUNING]   # hauteurs entendues a vide : [55, 82, 57, 50, 36, 36]
# codes de duree v3 (calibrage 3, lu sur les captures) : (duree en noires, code). Ordre decroissant (pour l'arrondi).
DUR_CODE = sorted([(Fraction(7, 2), 19), (Fraction(4), 2), (Fraction(3), 1), (Fraction(2), 3), (Fraction(7, 4), 22),
                   (Fraction(3, 2), 4), (Fraction(1), 6), (Fraction(3, 4), 7), (Fraction(1, 2), 9), (Fraction(3, 8), 10),
                   (Fraction(1, 4), 12), (Fraction(3, 16), 13), (Fraction(1, 8), 15), (Fraction(3, 32), 16),
                   (Fraction(1, 16), 18)], key=lambda t: -t[0])


# etiquettes affichees par TablEdit : case -> (etiquette si octet2 = 0, etiquette si octet2 = 1) ; None = « 0 » (pas de bouton)
PUSH_BASE, PULL_BASE = 55, 57
POUSSE = {0: ("3", "2'"), 4: ("4", "4"), 5: ("3'", "3'"), 7: ("5", "5"), 8: ("1", "1"), 9: ("4'", "4'"),
          12: ("6", "5'"), 13: ("1'", "1'"), 14: ('2"', '2"'), 16: ("7", "7"), 17: ("6'", "6'"), 19: ("8", "8"),
          20: ('4"', '4"'), 21: ("7'", "7'"), 24: ("9", "8'")}
TIRE = {0: ("3", "3"), 2: ("2'", "2'"), 3: ("4", "4"), 4: ("1", "1"), 5: ("3'", "3'"), 7: ("5", "5"),
        8: ("4'", "4'"), 9: ("6", "6"), 10: ('2"', '2"'), 12: ("7", "5'"), 13: ("1'", "1'"), 14: ("6'", "6'"),
        15: ("8", "8"), 16: ('4"', '4"'), 17: ("7'", "7'"), 19: ("9", "9"), 20: ("8'", "8'"), 21: ("10", "10"),
        24: ("11", "9'")}
POUSSE.update({28: ("10", "10"), 29: ("9'", "9'"), 31: ("11", "11"), 33: ("10'", "10'")})     # calibrage 2
TIRE.update({26: ("10'", "10'")})
STRING_PUSH, STRING_PULL, STRING_LH = 0, 2, 5       # indices de corde (0-based)
_TABLES = {"p": (POUSSE, PUSH_BASE, STRING_PUSH), "t": (TIRE, PULL_BASE, STRING_PULL)}


def tablet_label(button) -> str:
    """Etiquette TablEdit d'un bouton Loffet : 6'' -> 6\"."""
    return f"{button.num}{'' if button.rank == 1 else chr(39) if button.rank == 2 else chr(34)}"


def locate_button(button):
    """(corde, case, octet2) qui fait afficher a TablEdit la meme etiquette que `button`, ou None.

    Retourne aussi, dans le 4e element, 'exact' / 'hauteur' : 'hauteur' = etiquette differente (3e rangee...) mais meme note.
    """
    table, base, string = _TABLES[button.sens]
    want = tablet_label(button)
    for fret, labels in sorted(table.items()):
        for row, lab in enumerate(labels):
            if lab == want:
                return string, fret, row, "exact"
    fret = button.midi - base
    if fret in table:
        return string, fret, 0, "hauteur"
    return None


_ROOT_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def lh_fret(label: str) -> int:
    """Etiquette de main gauche (C, c, G#, eb, Bb...) -> case : basses 0..11, accords 12..23."""
    label = label.split("+")[0]          # accord double (a+f) : seul le premier bouton est ecrit (a calibrer dans TablEdit)
    pc = _ROOT_PC[label[0].upper()]
    if len(label) > 1:
        pc += 1 if label[1] == "#" else -1 if label[1] == "b" else 0
    return (pc % 12) + (0 if label[0].isupper() else 12)


def _pstring(s: str) -> bytes:
    b = s.encode("cp1252", errors="replace") + b"\0"
    return struct.pack("<H", len(b)) + b


def _track() -> bytes:
    rec = bytearray(0x44)
    rec[:len(TRACK_ACCORDION)] = TRACK_ACCORDION     # tel que TablEdit l'ecrit pour un accordeon
    return bytes(rec)


def duration_code(ql: Fraction) -> Tuple[int, bool]:
    """(code v3, approximation ?) : figure simple <= ql la plus proche."""
    for q, code in DUR_CODE:
        if q == ql:
            return code, False
    for q, code in DUR_CODE:
        if q <= ql:
            return code, True
    return DUR_CODE[-1][1], True


def _measure_signature(length: Fraction) -> Tuple[int, int]:
    """(numerateur, denominateur) d'une mesure de `length` noires."""
    for den in (4, 8, 16):
        num = length * den / 4
        if num.denominator == 1:
            return int(num), den
    return int(round(float(length) * 4)), 16


def _tempo(piece) -> int:
    m = re.match(r"(\d+\.?)=(\d+)", piece.tempo or "")
    if not m:
        return 100
    unit = {"1": 4.0, "2": 2.0, "4": 1.0, "8": 0.5}.get(m.group(1).rstrip("."), 1.0)
    if m.group(1).endswith("."):
        unit *= 1.5
    return max(20, min(300, int(round(int(m.group(2)) * unit))))


def build_tef(piece, solution=None, *, include_bass: bool = True) -> Tuple[bytes, Dict[str, int]]:
    """Retourne (octets du fichier, statistiques). Necessite la solution (boutons choisis) pour la main droite."""
    S = len(TUNING)
    stats = {"notes": 0, "approximations": 0, "bouton_different": 0, "bouton_inatteignable": 0,
             "accords_tronques": 0, "accords_doubles": 0}
    starts, sigs, t0 = [], [], 0
    for m in piece.measures:
        num, den = _measure_signature(m.length)
        sigs.append((num, den))
        starts.append(t0)
        t0 += (64 // den) * num
    events: Dict[int, bytes] = {}

    def put(measure, tick, string, fret, code, row=0):
        pos = ((starts[measure] + tick) * S + string) * 8
        if pos in events:
            return False
        events[pos] = bytes([fret + 1, code & 0x1F, row, 0, 0, 0, 0, 0])
        stats["notes"] += 1
        return True

    def tick_of(measure, start: Fraction) -> int:
        return int(round(float((start - piece.measures[measure].start) * TICKS_PER_QUARTER)))

    # --- main droite : une note par bouton, sur la corde du SENS du soufflet (1 = pousse, 3 = tire)
    for it in piece.items:
        if it.kind != "note" or it.grace or not it.buttons:
            continue
        code, approx = duration_code(it.dur if not it.tuplet else it.sounding)
        stats["approximations"] += int(approx)
        for _k, btn in enumerate(sorted(it.buttons, key=lambda b: -b.midi)):
            loc = locate_button(btn)
            if loc is None:
                stats["bouton_inatteignable"] += 1
                continue
            string, fret, row, kind = loc
            stats["bouton_different"] += int(kind != "exact")
            if not put(it.measure, tick_of(it.measure, it.start), string, fret, code, row):
                stats["accords_tronques"] += 1        # 2 notes sur la meme corde au meme instant : impossible

    # --- main gauche : etiquette du bouton (C = basse, c = accord) sur la corde 6
    if include_bass and solution is not None:
        for mi, plan in solution.measure_lh.items():
            for el in plan.elements:
                sl = el.slot
                if sl is None or not sl.label:
                    continue
                code, approx = duration_code(el.dur)
                stats["approximations"] += int(approx)
                stats["accords_doubles"] += int("+" in sl.label)
                put(mi, tick_of(mi, sl.start), STRING_LH, lh_fret(sl.label), code)

    first_full = next((sg for m, sg in zip(piece.measures, sigs) if not m.pickup), sigs[0] if sigs else (4, 4))
    from .playlist import has_loops
    from .playlist import playlist as _playlist
    segments = _playlist(piece.measures) if has_loops(piece.measures) else []
    stats["liste_de_lecture"] = len(segments)
    return assemble(piece.title or "", piece.composer or "", _tempo(piece), sigs, events, first_full,
                    playlist=segments or None), stats


def playlist_block(segments: List[Tuple[int, int]]) -> bytes:
    """Liste de lecture (boucles) telle que TablEdit 3.06 l'ecrit : `u16 taille d'entree (32)`, `u16 nombre d'entrees`, puis une
    entree de 32 octets par passage : `u16 mesure de debut`, `u16 mesure de fin` (1-based, incluses), 28 octets dont un nom
    facultatif en UTF-16 (ici vide). Releve sur scottish_v3_avec_boucle.tef : 1-8, 1-8, 9-16, 9-16 ; adresse du bloc a l'octet
    d'en-tete 0x80 (0 = pas de liste)."""
    out = struct.pack("<HH", 32, len(segments))
    for a, b in segments:
        out += struct.pack("<HH", a, b) + bytes(28)
    return out


def assemble(title: str, composer: str, tempo: int, sigs: List[Tuple[int, int]], events: Dict[int, bytes],
             first_full: Tuple[int, int], track: Optional[bytes] = None,
             playlist: Optional[List[Tuple[int, int]]] = None) -> bytes:
    """Assemble un fichier TEF v3 (meme ordre que create_tef.build). `events` : position -> 8 octets."""
    hdr = bytearray(0x100)
    struct.pack_into("<H", hdr, 0x02, 0x0306)
    struct.pack_into("<H", hdr, 0x04, 0x00B1)
    struct.pack_into("<H", hdr, 0x06, tempo)
    struct.pack_into("<I", hdr, 0x1C, 0x301)
    hdr[0x38:0x3C] = b"debt"
    struct.pack_into("<H", hdr, 0xCA, first_full[0])
    hdr[0xCC] = first_full[1]
    hdr[0xCD] = VERSION_FORMAT
    hdr[0xE6] = 2
    body = bytearray()

    def add(b: bytes) -> int:
        off = 0x100 + len(body)
        body.extend(b)
        return off

    struct.pack_into("<I", hdr, 0x40, add(_pstring(title)))
    struct.pack_into("<I", hdr, 0x44, add(_pstring(composer)))
    for k in (0x48, 0x4C, 0x50):
        struct.pack_into("<I", hdr, k, add(_pstring("")))
    meas = struct.pack("<HH", 0x0C, len(sigs)) + bytes(4)
    for num, den in sigs:
        meas += bytes([0, 0, 0, ((64 // den) * num) & 0xFF, den, num, 0, 0])
    struct.pack_into("<I", hdr, 0x5C, add(meas))
    struct.pack_into("<I", hdr, 0x60, add(struct.pack("<HH", 0x44, 1) + (track or _track())))
    if playlist:
        struct.pack_into("<I", hdr, 0x80, add(playlist_block(playlist)))        # boucles de la liste de lecture
    ev = b"".join(struct.pack("<I", p) + events[p] for p in sorted(events)) + struct.pack("<I", 0xFFFFFFFF)
    struct.pack_into("<I", hdr, 0x3C, add(ev))
    return bytes(hdr) + bytes(body)


# ---------------------------------------------------------------------------
# Fichiers de calibrage : a ouvrir dans TablEdit pour decouvrir le codage de l'accordeon diatonique
# ---------------------------------------------------------------------------
SAMPLE_TRACK_HEX = ("06000000630000001500000000000c0030770000290e272e3c3c0000000000004163636f7264696f6e00"
                    "4861726d6f6e6900")      # piste « Accordion » du vrai TEF (Scottish-a-Bethanie-GM.tef)


def accordion_track() -> bytes:
    raw = bytes.fromhex(SAMPLE_TRACK_HEX)
    return raw + bytes(0x44 - len(raw))

