"""Chargement et interrogation de la cartographie des claviers (claviers.json)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

DATA_FILE = Path(__file__).parent / "data" / "claviers.json"

_PITCH_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch_to_midi(name: str) -> int:
    """'F#4' -> 66, 'Eb5' -> 75 (C4 = 60)."""
    m = _PITCH_RE.match(name.strip())
    if not m:
        raise ValueError(f"Hauteur invalide dans le JSON : {name!r}")
    letter, acc, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    pc = _PC[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)
    return 12 * (octave + 1) + pc


def pc_from_name(name: str) -> int:
    """'G#' -> 8, 'Eb' -> 3, 'C' -> 0."""
    m = re.match(r"^([A-Ga-g])([#b]?)$", name.strip())
    if not m:
        raise ValueError(f"Nom de note invalide : {name!r}")
    return (_PC[m.group(1).upper()] + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)) % 12


def pitch_to_lily(name: str) -> str:
    """'F#4' -> "fis'" ; 'B2' -> 'b,' ; 'G3' -> 'g' (convention LilyPond : c = C3, c' = C4)."""
    m = _PITCH_RE.match(name.strip())
    if not m:
        raise ValueError(f"Hauteur invalide : {name!r}")
    letter, acc, octave = m.group(1).lower(), m.group(2), int(m.group(3))
    if acc == "#":
        base = letter + "is"
    elif acc == "b":
        base = {"e": "ees", "a": "aes"}.get(letter, letter + "es")
    else:
        base = letter
    n = octave - 3
    marks = "'" * n if n > 0 else "," * (-n)
    return base + marks


@dataclass(frozen=True)
class Button:
    """Un bouton de la main droite."""
    num: int
    rank: int          # 1, 2 ou 3
    sens: str          # 'p' (pousse) ou 't' (tire)
    pitch: str         # nom de la note tel qu'ecrit dans le JSON (ex. 'F#4')
    midi: int
    lily: str

    @property
    def id(self) -> str:
        return f"{self.num}{chr(39) * (self.rank - 1)}"

    @property
    def tab(self) -> str:
        return f"{self.sens}{self.id}"

    @property
    def x(self) -> float:
        """Position horizontale approximative (pour mesurer les deplacements)."""
        return float(self.num)


@dataclass(frozen=True)
class LHButton:
    """Un bouton de la main gauche (basse ou accord)."""
    label: str
    kind: str          # 'basse' | 'accord'
    sens: str
    root_pc: int
    quality: str       # 'maj' | 'min' | ''
    lily: str

    @property
    def pcs(self) -> frozenset:
        if self.kind == "basse":
            return frozenset({self.root_pc})
        third = 3 if self.quality == "min" else 4
        return frozenset({self.root_pc, (self.root_pc + third) % 12, (self.root_pc + 7) % 12})


@dataclass
class Keyboard:
    key: str
    name: str
    buttons: List[Button] = field(default_factory=list)
    lh: List[LHButton] = field(default_factory=list)

    def __post_init__(self):
        self._by_midi: Dict[int, List[Button]] = {}
        for b in self.buttons:
            self._by_midi.setdefault(b.midi, []).append(b)

    # ---- main droite ----
    @property
    def ranks(self) -> int:
        return max((b.rank for b in self.buttons), default=2)

    def buttons_for(self, midi: int, sens: Optional[str] = None) -> List[Button]:
        res = self._by_midi.get(midi, [])
        if sens:
            res = [b for b in res if b.sens == sens]
        return sorted(res, key=lambda b: (b.rank, b.num))

    def can_play(self, midi: int) -> bool:
        return midi in self._by_midi

    @property
    def midi_range(self):
        keys = list(self._by_midi)
        return (min(keys), max(keys)) if keys else (0, 0)

    def export_note_map(self) -> dict:
        """Vue 'note -> boutons' (format propose dans le cahier des charges)."""
        out: dict = {"notes_droite": {}, "basses_gauche": {}}
        for midi in sorted(self._by_midi):
            bl = self._by_midi[midi]
            name = bl[0].pitch
            out["notes_droite"][name] = [
                {"bouton": b.id, "sens": b.sens, "rang": b.rank}
                for b in sorted(bl, key=lambda b: (b.sens, b.rank, b.num))
            ]
        for b in self.lh:
            out["basses_gauche"].setdefault(b.label, []).append(
                {"sens": b.sens, "type": b.kind}
            )
        return out


def _parse_button_id(bid: str):
    m = re.match(r"^(\d+)('{0,2})$", bid)
    if not m:
        raise ValueError(f"Identifiant de bouton invalide : {bid!r}")
    return int(m.group(1)), len(m.group(2)) + 1


def _resolve(raw: dict, key: str, seen=()) -> dict:
    """Applique l'heritage 'herite' et retourne {'pousse': {}, 'tire': {}, 'gauche': []}."""
    if key in seen:
        raise ValueError(f"Heritage circulaire pour le clavier {key}")
    spec = raw["claviers"][key]
    if "herite" in spec:
        base = _resolve(raw, spec["herite"], seen + (key,))
    else:
        base = {"pousse": {}, "tire": {}, "gauche": []}
    droite = spec.get("droite", {})
    for sens in ("pousse", "tire"):
        base[sens].update(droite.get(sens, {}))
        base[sens].update(spec.get("surcharges_droite", {}).get(sens, {}))
        base[sens].update(spec.get("ajouts_droite", {}).get(sens, {}))
    base["gauche"] = list(base["gauche"]) + list(spec.get("gauche", [])) + list(spec.get("ajouts_gauche", []))
    base["nom"] = spec.get("nom", key)
    return base


class KeyboardError(ValueError):
    """claviers.json (ou un fichier --claviers-json) est introuvable, illisible ou mal forme ; le message dit quoi corriger."""


_KEYBOARD_KEYS = {"nom", "herite", "droite", "surcharges_droite", "ajouts_droite", "gauche", "ajouts_gauche"}
_BUTTON_ID_RE = re.compile(r"^\d+'{0,2}$")
_NOTE_NAME_RE = re.compile(r"^[A-Ga-g][#b]?$")


def validate_raw(raw) -> List[str]:
    """Verifie la structure d'un claviers.json ; retourne la liste (eventuellement vide) des problemes, chacun avec son chemin."""
    errs: List[str] = []
    if not isinstance(raw, dict):
        return ["la racine du fichier doit etre un objet JSON { ... }"]
    kbs = raw.get("claviers")
    if not isinstance(kbs, dict) or not kbs:
        return ["« claviers » doit etre un objet non vide : { \"nom_du_clavier\": { ... } }"]
    default = raw.get("clavier_par_defaut")
    if default is not None and default not in kbs:
        errs.append(f"clavier_par_defaut : {default!r} n'existe pas dans « claviers » ({', '.join(kbs)})")

    def check_side(where: str, side) -> None:
        if not isinstance(side, dict):
            errs.append(f"{where} : objet attendu {{ \"pousse\": {{...}}, \"tire\": {{...}} }}")
            return
        for sens, buttons in side.items():
            if sens not in ("pousse", "tire"):
                errs.append(f"{where}.{sens} : seules les cles « pousse » et « tire » existent")
                continue
            if not isinstance(buttons, dict):
                errs.append(f"{where}.{sens} : objet attendu {{ \"1\": \"B2\", ... }}")
                continue
            for bid, pitch in buttons.items():
                if not _BUTTON_ID_RE.match(str(bid)):
                    errs.append(f"{where}.{sens}[{bid!r}] : numero de bouton invalide (attendu 1, 2'... : apostrophe = rangee suivante)")
                if not isinstance(pitch, str) or not _PITCH_RE.match(pitch.strip()):
                    errs.append(f"{where}.{sens}[{bid!r}] : note invalide {pitch!r} (attendu ex. G4, F#4, Eb5)")

    def check_lh(where: str, entries) -> None:
        if not isinstance(entries, list):
            errs.append(f"{where} : liste attendue")
            return
        for i, e in enumerate(entries):
            w = f"{where}[{i}]"
            if not isinstance(e, dict):
                errs.append(f"{w} : objet attendu")
                continue
            for k in ("label", "type", "sens", "racine"):
                if k not in e:
                    errs.append(f"{w} : champ « {k} » manquant")
            if e.get("type") not in (None, "basse", "accord"):
                errs.append(f"{w}.type : {e.get('type')!r} (attendu « basse » ou « accord »)")
            if e.get("sens") not in (None, "p", "t"):
                errs.append(f"{w}.sens : {e.get('sens')!r} (attendu « p » ou « t »)")
            if "racine" in e and not (isinstance(e["racine"], str) and _NOTE_NAME_RE.match(e["racine"].strip())):
                errs.append(f"{w}.racine : nom de note invalide {e['racine']!r} (attendu ex. C, G, F#, Bb)")
            if e.get("type") == "accord" and e.get("qualite") not in ("maj", "min", None):
                errs.append(f"{w}.qualite : {e.get('qualite')!r} (attendu « maj » ou « min »)")

    for name, spec in kbs.items():
        if name.startswith("_"):
            continue
        w = f"claviers.{name}"
        if not isinstance(spec, dict):
            errs.append(f"{w} : objet attendu")
            continue
        for k in spec:
            if k not in _KEYBOARD_KEYS and not k.startswith("_"):
                errs.append(f"{w}.{k} : cle inconnue (admises : {', '.join(sorted(_KEYBOARD_KEYS))})")
        parent = spec.get("herite")
        if parent is not None:
            if parent not in kbs:
                errs.append(f"{w}.herite : le clavier {parent!r} n'existe pas")
            else:                                           # boucle d'heritage
                seen, cur = {name}, parent
                while cur is not None and cur in kbs and isinstance(kbs[cur], dict):
                    if cur in seen:
                        errs.append(f"{w}.herite : heritage circulaire ({' -> '.join(list(seen) + [cur])})")
                        break
                    seen.add(cur)
                    cur = kbs[cur].get("herite")
        for side in ("droite", "surcharges_droite", "ajouts_droite"):
            if side in spec:
                check_side(f"{w}.{side}", spec[side])
        for side in ("gauche", "ajouts_gauche"):
            if side in spec:
                check_lh(f"{w}.{side}", spec[side])
        if parent is None and not any(spec.get("droite", {}).get(s) for s in ("pousse", "tire") if isinstance(spec.get("droite"), dict)):
            errs.append(f"{w} : aucun bouton de main droite (« droite » vide) et pas d'« herite »")
    for sect in ("accords_etendus", "motifs_par_mesure", "motifs_candidats"):
        if sect in raw and not isinstance(raw[sect], dict):
            errs.append(f"{sect} : objet attendu")
    return errs


def load_raw(path: Optional[Path] = None) -> dict:
    """Lit et VALIDE un fichier de claviers ; KeyboardError (message clair) au lieu d'une trace Python."""
    f = Path(path) if path else DATA_FILE
    try:
        with open(f, encoding="utf8") as fh:
            raw = json.load(fh)
    except FileNotFoundError as e:
        raise KeyboardError(f"Fichier de claviers introuvable : {f}") from e
    except json.JSONDecodeError as e:
        raise KeyboardError(f"{f.name} n'est pas du JSON valide : {e.msg} (ligne {e.lineno}, colonne {e.colno})") from e
    except (OSError, UnicodeDecodeError) as e:
        raise KeyboardError(f"{f.name} est illisible : {e}") from e
    errs = validate_raw(raw)
    if errs:
        shown = "\n  - ".join(errs[:12])
        more = f"\n  ... et {len(errs) - 12} autre(s)" if len(errs) > 12 else ""
        raise KeyboardError(f"{f.name} est mal forme ({len(errs)} probleme(s)) :\n  - {shown}{more}")
    return raw


def available_keyboards(path: Optional[Path] = None) -> List[str]:
    return [k for k in load_raw(path)["claviers"] if not k.startswith("_")]


def load_keyboard(key: Optional[str] = None, path: Optional[Path] = None) -> Keyboard:
    raw = load_raw(path)
    key = key or raw.get("clavier_par_defaut", "2_rangs_8_basses")
    if key not in raw["claviers"]:
        raise KeyboardError(f"Clavier inconnu : {key!r}. Disponibles : {', '.join(k for k in raw['claviers'] if not k.startswith('_'))}")
    res = _resolve(raw, key)
    buttons: List[Button] = []
    for sens_name, sens in (("pousse", "p"), ("tire", "t")):
        for bid, pitch in res[sens_name].items():
            num, rank = _parse_button_id(bid)
            buttons.append(Button(num, rank, sens, pitch, pitch_to_midi(pitch), pitch_to_lily(pitch)))
    lh = [
        LHButton(
            label=e["label"], kind=e["type"], sens=e["sens"],
            root_pc=pc_from_name(e["racine"]), quality=e.get("qualite", ""),
            lily=e.get("lily", ""),
        )
        for e in res["gauche"]
    ]
    return Keyboard(key=key, name=res["nom"], buttons=buttons, lh=lh)


def union_lily(lilys) -> str:
    """Union des notes de plusieurs accords LilyPond : ['<a c e>', '<f a c>'] -> '<f a c e>' (accord double joue ensemble)."""
    names = []
    for ly in lilys:
        for n in ly.strip("<>").split():
            if n not in names:
                names.append(n)
    order = "cdefgab"
    names.sort(key=lambda n: (order.index(n[0]) - 2) % 7)       # de la ... a gamme commencant par do : ordre stable
    return "<" + " ".join(names) + ">"


def load_extended_chords(path: Optional[Path] = None) -> Dict[tuple, dict]:
    """Table 'accords etendus' : {(racine_pc, extension): {'basse': 'D', 'accords': ['f']}} (ex. Dm7 -> D + f)."""
    import re
    pcs = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    out: Dict[tuple, dict] = {}
    for name, rule in load_raw(path).get("accords_etendus", {}).items():
        if name.startswith("_"):
            continue
        m = re.match(r"^([A-G])([#b]?)(.+)$", name)
        if m:
            pc = (pcs[m.group(1)] + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)) % 12
            out[(pc, m.group(3))] = rule
    return out


def load_motif_candidates(path: Optional[Path] = None) -> Dict[str, list]:
    """Motifs candidats par signature (du plus caracteristique au dernier recours) : {'8/4': ['3-3-2', '2-2-2-2', '4-4']}."""
    raw = load_raw(path)
    return {k: v for k, v in raw.get("motifs_candidats", {}).items() if not k.startswith("_")}


def load_motifs(path: Optional[Path] = None) -> Dict[str, str]:
    raw = load_raw(path)
    return {k: v for k, v in raw.get("motifs_par_mesure", {}).items() if not k.startswith("_")}
