"""Lecture des noms d'accords ecrits dans une partition : anglais (Am, Dm7, FMaj7), italien/francais (LAm, REm7, Fa/SOL),
allemand (Fis, Es, H). Le resultat est une figure anglaise comprise par music21 (`harmony.ChordSymbol`), ex. 'Dm7', 'F/G'.

    parse_chord_name("REm7")   -> "Dm7"
    parse_chord_name("Fa/SOL") -> "F/G"
    parse_chord_name("D/Fis")  -> "D/F#"
    parse_chord_name("Am7")    -> "Am7"
    parse_chord_name("bonjour") -> None
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

_ITALIAN = {"DO": "C", "RE": "D", "MI": "E", "FA": "F", "SOL": "G", "LA": "A", "SI": "B"}
_ACC = {"#": "#", "\u266f": "#", "b": "b", "\u266d": "b", "\u266e": ""}       # dieze, bemol, becarre

# allemand : racine + 'is' / 'es' / 'as' ; H = si naturel, B = si bemol (traite seulement si la graphie allemande est evidente)
_GERMAN_RE = re.compile(r"^([A-Ga-gHh])(is|es|s)?(?=$|[^a-zA-Z]|m|M)")

_QUALITY = [                                   # (motif, remplacement) appliques dans l'ordre sur le suffixe
    (r"^(?:min|mi|m|-)(?!aj)", "m"),
    (r"^(?:maj|Maj|MAJ|M|\u0394)", "maj"),
]


def _root(tok: str) -> Optional[Tuple[str, str]]:
    """Retourne (racine anglaise avec alteration, reste) ou None."""
    up = tok.upper()
    for name in ("SOL", "DO", "RE", "MI", "FA", "LA", "SI"):          # italien, insensible a la casse
        if up.startswith(name):
            rest = tok[len(name):]
            # 'La' / 'Re' ... doivent etre seuls ou suivis d'une qualite/alteration, pas d'une autre lettre de mot
            if rest and rest[0].isalpha() and rest[0] not in "mMsdaA+-" and rest[0] != "b":
                continue
            root = _ITALIAN[name]
            if rest[:1] in ("#", "\u266f"):
                root, rest = root + "#", rest[1:]
            elif rest[:1] in ("b", "\u266d") and not rest.startswith("bo"):
                root, rest = root + "b", rest[1:]
            return root, rest
    m = _GERMAN_RE.match(tok)
    if m and (m.group(2) or m.group(1) in "Hh"):
        letter, suf = m.group(1).upper(), m.group(2) or ""
        base = "B" if letter == "H" else letter
        if letter == "H":
            alt = "b" if suf in ("es", "s") else ("#" if suf == "is" else "")
            base = "B"
        else:
            alt = "#" if suf == "is" else ("b" if suf in ("es", "s") else "")
        return base + alt, tok[m.end():]
    if tok[:1] in "ABCDEFG":
        root, rest = tok[0], tok[1:]
        if rest[:1] in ("#", "\u266f"):
            root, rest = root + "#", rest[1:]
        elif rest[:1] in ("b", "\u266d"):
            root, rest = root + "b", rest[1:]
        return root, rest
    return None


def _suffix(rest: str) -> Optional[str]:
    rest = rest.strip().replace("(", "").replace(")", "")
    out = ""
    for pat, rep in _QUALITY:
        m = re.match(pat, rest)
        if m:
            out, rest = rep, rest[m.end():]
            break
    if re.fullmatch(r"(?:maj|m)?(?:\d{1,2})?(?:sus[24]?|add\d{1,2}|dim|aug|\+|\u00f8|b5|#5|b9|#9|b13|#11|[\d])*", out + rest) is None:
        return None
    rest = rest.replace("\u00f8", "m7b5").replace("+", "aug")
    return out + rest


def parse_chord_name(s: str) -> Optional[str]:
    """Nom d'accord (toute langue) -> figure anglaise, ou None si ce n'est pas un accord."""
    s = (s or "").strip().replace("\u2013", "-")
    if not s or len(s) > 14 or " " in s:
        return None
    main, _, bass = s.partition("/")
    if not main:
        return None
    r = _root(main)
    if r is None:
        return None
    root, rest = r
    suf = _suffix(rest)
    if suf is None:
        return None
    # un nom italien simple en minuscule ('la', 'mi', 'si'...) est un mot, pas un accord, sauf s'il est en majuscules
    if main[:2].isalpha() and main[:2].lower() in ("la", "re", "mi", "si", "do", "fa") and not (main[:2].isupper() or main[0].isupper()):
        return None
    out = root + suf
    if bass:
        b = _root(bass)
        if b is None or _suffix(b[1]) not in ("",):
            return None
        out += "/" + b[0]
    return out
