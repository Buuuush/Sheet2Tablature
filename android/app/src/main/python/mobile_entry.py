"""Point d'entree Python de l'app Android (Chaquopy) : partition (MusicXML, PDF, photo) -> JSON de tablature.

Hors ligne : ni LilyPond, ni Audiveris, ni serveur. Les photos et scans sont lus par homr (moteur d'Andromr) dont les
modeles sont telecharges une seule fois. On appelle ensuite le coeur de accordeon_tab (analyse, solveur, soufflet, basses)
et on exporte la solution sous forme de donnees que l'app dessine elle-meme.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import os


def setup(files_dir: str) -> None:
    """A appeler une fois au demarrage : dossiers de travail (modeles, reglages music21) dans le stockage prive de l'app."""
    os.environ["HOME"] = files_dir
    os.environ["ACCORDEON_MODELS"] = os.path.join(files_dir, "models")


def models_missing() -> list:
    from homr import models
    return models.missing()


def download_models() -> str:
    """Telecharge les modeles de lecture (une seule fois). Retourne "ok" ou un message d'erreur."""
    try:
        from homr import models
        models.ensure()
        return "ok"
    except Exception as e:
        return str(e)


def progress() -> str:
    """Etat pour l'interface (appele en boucle pendant un calcul ou un telechargement)."""
    from homr.appglobals import appdata
    return json.dumps({"state": appdata.homr_state, "percent": appdata.homr_progress,
                       "download": appdata.download_progress, "asset": appdata.downloaded_assets})


def _num(q) -> float:
    return float(q)


def _measures(sol) -> list:
    piece = sol.piece
    by_m: dict = {}
    for it in piece.items:
        by_m.setdefault(it.measure, []).append(it)
    out = []
    for mi, m in enumerate(piece.measures):
        rh = []
        for it in by_m.get(mi, []):
            btns = it.buttons or []
            rh.append({"d": _num(it.dur), "r": it.kind == "rest" or not btns, "g": bool(it.grace), "tie": bool(it.tie_next),
                       "tp": list(it.tuplet) if it.tuplet else None,
                       "b": [{"n": b.num, "k": b.rank, "s": b.sens} for b in btns]})
        lh = []
        plan = sol.measure_lh.get(mi)
        if plan:
            for e in plan.elements:
                s = e.slot
                lab = s.label if s is not None and s.label else ""
                lh.append({"d": _num(e.dur), "t": e.letter, "l": lab, "s": (s.sens if s is not None else "")})
        out.append({"n": m.number, "pickup": m.pickup, "rs": m.repeat_start, "re": m.repeat_end or 0,
                    "volta": m.volta_numbers or [], "len": _num(m.length), "rh": rh, "lh": lh})
    return out


def convert_file(src: str, outdir: str, clavier: str = "auto", mesure: str = "", transpose: str = "",
                 basses: str = "motif", titre: str = "") -> str:
    """Retourne un JSON {ok, error?, title, keyboard, time_sig, tempo, notes[], measures[]}."""
    import os
    os.environ.setdefault("HOME", str(outdir))      # music21 ecrit ses reglages dans ~ : sur Android, un dossier inscriptible
    try:
        from accordeon_tab.cli import convert
        tr = transpose.strip() or 0
        rep = convert(src, outdir, clavier=clavier, lh_mode=basses, transpose=tr, title=titre or None,
                      time_sig=mesure or None, engine="andromr", formats=(), export_keyboard=False, export_tef=False,
                      auto_install=False, bars_per_line=0)
        sol = rep.solution
        p = sol.piece
        return json.dumps({"ok": True, "title": p.title or Path(src).stem, "composer": p.composer, "keyboard": rep.keyboard,
                           "time_sig": p.time_sig, "tempo": p.tempo, "notes": rep.notes, "unreliable": rep.unreliable,
                           "tab_text": Path(rep.outputs["tablature"]).read_text(encoding="utf8"),
                           "measures": _measures(sol)}, ensure_ascii=False)
    except Exception as e:  # frontiere volontaire : l'app affiche le message
        name = type(e).__name__
        text = str(e)
        if "MODELES_ABSENTS" in text:
            return json.dumps({"ok": False, "need_models": True, "error": "Les modèles de lecture des partitions (61 Mo) ne sont pas encore sur le téléphone."})
        if name == "OMRError":
            msg = "Lecture de la partition impossible : " + text.splitlines()[0][:300]
        else:
            msg = f"{name} : {text}"
        return json.dumps({"ok": False, "error": msg, "trace": traceback.format_exc()[-1500:]}, ensure_ascii=False)
