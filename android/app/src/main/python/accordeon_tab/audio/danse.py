"""Indice de style `--danse` (TODO_AUDIO M4) : mesure, grille rythmique et plage de tempo plausibles d'une danse.

Les plages de tempo sont des ORDRES DE GRANDEUR larges (pulsations par minute, la pulsation etant la noire, ou la noire pointee en mesure
composee) : elles ne servent qu'a corriger une erreur d'un facteur 2 de la battue, jamais a imposer un tempo. Elles n'ont pas ete validees
sur un corpus : le premier appel a `--diagnostic`-audio / eval les mesurera.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Danse:
    name: str
    time_sig: str          # mesure imposee
    quantize: str          # auto | binaire | ternaire
    bpm: Tuple[float, float]   # plage plausible de la pulsation (par minute)
    label: str


DANSES = {d.name: d for d in (
    Danse("reel", "4/4", "binaire", (85, 145), "reel (4/4)"),
    Danse("scottish", "4/4", "binaire", (85, 130), "scottish (4/4)"),
    Danse("polka", "2/4", "binaire", (105, 150), "polka (2/4)"),
    Danse("jig", "6/8", "auto", (85, 150), "jig (6/8)"),
    Danse("slip-jig", "9/8", "auto", (80, 140), "slip jig (9/8)"),
    Danse("valse", "3/4", "binaire", (90, 200), "valse (3/4)"),
    Danse("mazurka", "3/4", "binaire", (90, 180), "mazurka (3/4)"),
)}


def get(name: Optional[str]) -> Optional[Danse]:
    if not name:
        return None
    try:
        return DANSES[name.strip().lower()]
    except KeyError:
        from .io import AudioError
        raise AudioError(f"danse inconnue : '{name}' (choix : {', '.join(DANSES)})") from None


def fix_tempo_octave(beats, bpm: float, rng: Tuple[float, float]):
    """Corrige une battue d'un facteur 2 (temps doubles ou ignores) quand la plage de la danse le justifie.
    Retourne (temps, bpm, 'double'|'moitie'|'')."""
    import numpy as np
    lo, hi = rng
    b = np.asarray(beats, dtype=float)
    if bpm > hi * 1.15 and lo * 0.85 <= bpm / 2 <= hi * 1.05:
        return b[0::2], bpm / 2, "moitie"                    # on garde un temps sur deux
    if bpm < lo * 0.87 and lo * 0.95 <= bpm * 2 <= hi * 1.15:
        mid = (b[:-1] + b[1:]) / 2
        return np.sort(np.concatenate([b, mid])), bpm * 2, "double"       # on ajoute les milieux
    return b, bpm, ""


def suggest(time_sig: str, compound: bool, grid: int) -> str:
    """Danse probable d'apres la mesure et la grille lues, avec l'alternative a essayer si c'est faux."""
    if time_sig == "9/8":
        return "danse probable : slip jig. Si c'est faux : --danse mazurka (3/4) ou --danse valse."
    if time_sig == "6/8" or compound:
        return "danse probable : jig. Si c'est faux : --danse polka (2/4) ou --danse scottish (4/4)."
    if time_sig == "3/4":
        return "danse probable : valse ou mazurka. Si les barres de mesure sont decalees : --danse jig (6/8) ou --danse slip-jig (9/8)."
    if time_sig in ("4/4", "2/2"):
        return "danse probable : reel ou scottish. Si c'est faux : --danse jig (6/8), --danse polka (2/4) ou --danse valse (3/4)."
    if time_sig == "2/4":
        return "danse probable : polka. Si c'est faux : --danse reel (4/4) ou --danse jig (6/8)."
    return ""


def names() -> List[str]:
    return list(DANSES)
