"""Structures de donnees internes + utilitaires de durees (unite : noire = 1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import List, Optional, Tuple

# durees representables par une seule figure (avec au plus un point), en noires
_SIMPLE = [
    (Fraction(6), "1."), (Fraction(4), "1"), (Fraction(3), "2."), (Fraction(2), "2"),
    (Fraction(3, 2), "4."), (Fraction(1), "4"), (Fraction(3, 4), "8."), (Fraction(1, 2), "8"),
    (Fraction(3, 8), "16."), (Fraction(1, 4), "16"), (Fraction(3, 16), "32."), (Fraction(1, 8), "32"),
]
_LILY_BY_QL = {ql: s for ql, s in _SIMPLE}


def as_fraction(x) -> Fraction:
    """Convertit une duree music21 (float / Fraction) en Fraction propre (limite 1/48 pour les triolets)."""
    if isinstance(x, Fraction):
        return x
    return Fraction(x).limit_denominator(96)


def is_simple(ql: Fraction) -> bool:
    return ql in _LILY_BY_QL


def lily_dur(ql: Fraction) -> str:
    """1 -> '4', 3/2 -> '4.', 1/2 -> '8'."""
    try:
        return _LILY_BY_QL[ql]
    except KeyError as exc:
        raise ValueError(f"Duree non representable par une seule figure : {ql}") from exc


_QL_BY_LILY = {v: k for k, v in _LILY_BY_QL.items()}


def ql_from_lily(s: str) -> Fraction:
    """'4.' -> 3/2 ; '8' -> 1/2."""
    return _QL_BY_LILY[s]


def split_duration(ql: Fraction) -> List[Fraction]:
    """Decoupe une duree quelconque en figures simples (a lier ou a completer par des silences)."""
    out: List[Fraction] = []
    rest = Fraction(ql)
    guard = 0
    while rest > 0 and guard < 32:
        guard += 1
        for v, _ in _SIMPLE:
            if v <= rest:
                out.append(v)
                rest -= v
                break
        else:  # plus petit que la plus petite figure : on abandonne le reliquat
            break
    return out


@dataclass
class Item:
    """Un element note de la main droite (une figure : note, accord, silence ou ornement)."""
    kind: str                       # 'note' | 'rest'
    start: Fraction                 # position absolue (noires)
    dur: Fraction                   # duree ecrite (hors triolet)
    midis: List[int] = field(default_factory=list)
    names: List[str] = field(default_factory=list)   # 'F#4', 'Eb5' ...
    tie_next: bool = False
    tie_prev: bool = False
    tuplet: Optional[Tuple[int, int]] = None          # (actual, normal) ex. (3, 2)
    grace: Optional[str] = None                       # None | 'appoggiatura' | 'acciaccatura'
    measure: int = 0                                  # index de mesure (0-based)
    chain: int = -1                                   # identifiant de chaine de liaisons
    buttons: Optional[list] = None                    # rempli par le solveur (liste de Button)
    fixes: List[str] = field(default_factory=list)    # transpositions d'octave etc.

    @property
    def sounding(self) -> Fraction:
        """Duree reelle (tient compte du triolet ; nulle pour un ornement)."""
        if self.grace:
            return Fraction(0)
        if self.tuplet:
            a, n = self.tuplet
            return self.dur * Fraction(n, a)
        return self.dur

    @property
    def end(self) -> Fraction:
        return self.start + self.sounding


@dataclass
class Harmony:
    """Harmonie de la main gauche a partir d'un instant donne."""
    start: Fraction
    root_pc: int
    quality: str = ""        # 'maj' | 'min' | '' (inconnue)
    source: str = "lh"       # 'lh' | 'chord-symbol' | 'auto'
    ext: str = ""            # extension : 'm7' | 'maj7' | '7' | 'sus2' | 'sus4' | 'm9' | '9'... ('' = triade)
    bass_pc: Optional[int] = None   # basse differente de la fondamentale (F/G -> 7) ; None = fondamentale


@dataclass
class LHEvent:
    """Evenement de main gauche reellement ecrit dans la partition (mode explicite)."""
    start: Fraction
    dur: Fraction
    kind: str                # 'basse' | 'accord'
    harmony: Harmony


@dataclass
class MeasureInfo:
    index: int
    number: int
    start: Fraction
    length: Fraction                # duree reelle du contenu
    nominal: Fraction               # duree theorique selon la signature
    time_sig: str
    pickup: bool = False
    repeat_start: bool = False
    repeat_end: Optional[int] = None   # nombre de passages (2 par defaut) si barre de reprise de fin
    volta_numbers: Optional[List[int]] = None
    volta_id: Optional[int] = None
    new_system: bool = False           # la mesure commence un nouveau systeme (retour a la ligne de la partition)

    @property
    def is_partial(self) -> bool:
        return self.length != self.nominal


@dataclass
class Piece:
    title: str = ""
    subtitle: str = ""
    composer: str = ""
    poet: str = ""
    title_found: bool = False
    chords_reliable: bool = False      # symboles d'accords lus dans le texte exact du PDF (pas par OCR)
    key_lily: str = "c \\major"
    time_sig: str = "4/4"
    tempo: str = "4=100"
    rh_octave_change: int = 0        # clef de la main droite avec « 8 » : -1 (8 vb) / +1 (8 va) ; hauteurs deja sonnantes
    tempo_found: bool = False        # True si le tempo vient de la partition (metronome, OCR ou option)
    measures: List[MeasureInfo] = field(default_factory=list)
    items: List[Item] = field(default_factory=list)
    harmonies: List[Harmony] = field(default_factory=list)
    lh_events: List[LHEvent] = field(default_factory=list)
    marks: List[Tuple[int, str]] = field(default_factory=list)   # (index de mesure, mot-cle de renvoi : DC, Segno, Coda...)
    lh_ignored: str = ""             # explication quand une portee de main gauche presente a ete ecartee
    lh_source: str = "aucune"        # 'portee main gauche' | 'symboles d'accords' | 'harmonisation automatique' | 'aucune'
    warnings: List[str] = field(default_factory=list)

    def warn(self, msg: str):
        if msg not in self.warnings:
            self.warnings.append(msg)
