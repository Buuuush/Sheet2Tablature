"""Marques de renvoi (segno, coda, Fine, D.C., D.S., « al Coda »...) : detection et affichage.

Le programme ne deplie pas les renvois : il les ecrit dans la tablature (commentaire `%mark:MOT`, ignore par Tabliato)
et au-dessus de la portee dans le PDF. 'avant' = au debut de la mesure (segno, coda), 'apres' = a la fin (D.C., Fine...).
"""
from __future__ import annotations

import re
from typing import Optional

# mot-cle -> (markup LilyPond, avant|apres)
MARKS = {
    "Segno": (r'\musicglyph "scripts.segno"', "avant"),
    "Coda": (r'\musicglyph "scripts.coda"', "avant"),
    "ToCoda": (r'\italic "To Coda"', "apres"),
    "Fine": (r'\italic "Fine"', "apres"),
    "DC": (r'\italic "D.C."', "apres"),
    "DCalFine": (r'\italic "D.C. al Fine"', "apres"),
    "DCalCoda": (r'\italic "D.C. al Coda"', "apres"),
    "DS": (r'\italic "D.S."', "apres"),
    "DSalFine": (r'\italic "D.S. al Fine"', "apres"),
    "DSalCoda": (r'\italic "D.S. al Coda"', "apres"),
}


def lily_mark(spec: str) -> Optional[str]:
    """'DSalCoda+Coda' -> code LilyPond d'une seule marque (deux marques sur la meme barre s'ecraseraient)."""
    kws = spec.split("+")
    if any(k not in MARKS for k in kws):
        return None
    inner = " ".join(MARKS[k][0] if len(kws) == 1 else f'{MARKS[k][0]} \\hspace #1' for k in kws)
    body = r"\mark \markup { " + (inner if len(kws) == 1 else r"\concat { " + inner + " }") + " }"
    if any(MARKS[k][1] == "apres" for k in kws):                       # fin de mesure : alignee a droite sur la barre
        body = (r"\once \override Score.RehearsalMark.break-visibility = #'#(#t #t #f) "
                r"\once \override Score.RehearsalMark.self-alignment-X = #RIGHT " + body)
    return body


_BY_CLASS = {"Segno": "Segno", "Coda": "Coda", "Fine": "Fine", "DaCapo": "DC", "DaCapoAlFine": "DCalFine",
             "DaCapoAlCoda": "DCalCoda", "DalSegno": "DS", "DalSegnoAlFine": "DSalFine", "DalSegnoAlCoda": "DSalCoda"}


def keyword_for_class(name: str) -> Optional[str]:
    return _BY_CLASS.get(name)


def keyword_for_text(text: str) -> Optional[str]:
    """'D.S. al Coda' -> 'DSalCoda' ; 'to coda' -> 'ToCoda' ; texte quelconque -> None."""
    t = re.sub(r"[\s.\-_]+", "", (text or "").lower())
    t = t.replace("\U0001d10b", "segno").replace("\U0001d10c", "coda")
    table = {"dc": "DC", "dcalfine": "DCalFine", "dcalcoda": "DCalCoda", "ds": "DS", "dsalfine": "DSalFine",
             "dsalcoda": "DSalCoda", "tocoda": "ToCoda", "fine": "Fine", "segno": "Segno", "coda": "Coda",
             "dalsegno": "DS", "dacapo": "DC", "alsegno": "DS"}
    return table.get(t)
