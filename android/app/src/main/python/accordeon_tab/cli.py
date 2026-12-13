"""Ligne de commande : partition (PDF/PNG/JPG/MusicXML) -> tablature CADB (PDF + PNG).

`convert()` enchaine des etapes separees et testables :
  _read_source -> _resolve_transpose -> analyze -> _enrich_piece -> solve/tablature -> _export_tef -> render -> _assess_reliability.
`main()` traite un lot de fichiers : une erreur sur un fichier n'arrete jamais les suivants.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__, diag
from .analysis import analyze
from .audio.io import AUDIO_EXT, AudioError
from .keyboard import KeyboardError, available_keyboards, load_keyboard
from .omr import OMRError, available_engines, to_musicxml, validate_source
from .render import RenderError, export_tabliato_keyboard, render
from .setup_tools import InstallRefused
from .solver import Options, solve
from .tabgen import build_dtb, generate_tab

_IMG_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg")
_XML_SUFFIXES = (".xml", ".mxl", ".musicxml")


@dataclass
class Report:
    outputs: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    keyboard: str = ""
    solution: Any = None        # Solution du solveur (utilisee par l'app Android pour dessiner la tablature)
    unreliable: str = ""        # non vide : la lecture de la partition est peu fiable (affiche en tete a l'ecran)


@dataclass
class _Read:
    """Resultat de l'etape « source -> MusicXML »."""
    xml: Path
    vec_msg: str = ""
    audio_info: Any = None                            # AudioInfo (module audio, facultatif) ou None
    extra_stats: dict = field(default_factory=dict)   # statistiques posees avant la resolution (audio, couverture...)
    fix_msgs: List[str] = field(default_factory=list)
    recovered: List = field(default_factory=list)
    leading_rec: List = field(default_factory=list)


# ---------------------------------------------------------------------------------------------- etapes de convert()
def _read_source(src: Path, outdir: Path, base: str, rep: Report, *, engine, dpi_omr, prepare_image, interline,
                 auto_install, vector, time_sig, tempo, audio_opts) -> _Read:
    """Source (PDF / image / MusicXML / audio) -> chemin d'un MusicXML ; recupere au passage un systeme que l'OMR aurait ecarte."""
    ext = src.suffix.lower()
    xml: Optional[Path] = None
    rd = _Read(xml=src)
    if ext not in AUDIO_EXT:
        validate_source(src)                    # fichier illisible : on le dit tout de suite, avant toute lecture ou installation
    if ext in AUDIO_EXT:
        # enregistrement sonore : la melodie est extraite puis ecrite en MusicXML ; tout le reste de la chaine est inchange
        from .audio import AudioOptions
        from .audio import to_musicxml as audio_to_musicxml
        ao = audio_opts or AudioOptions()
        ao.time_sig = ao.time_sig or time_sig
        ao.tempo = ao.tempo or tempo
        ao.auto_install = auto_install
        xml, rd.audio_info = audio_to_musicxml(src, outdir / "_audio", ao)
        for k_, f_ in rd.audio_info.files.items():
            if k_ != "musicxml":
                rep.outputs[k_] = f_
    if xml is None and ext == ".pdf" and vector:
        from . import pdfvec
        from .metadata import from_pdf
        pm = from_pdf(src)
        xml, rd.vec_msg = pdfvec.try_convert(src, outdir / "_omr" / f"{base}_vectoriel.musicxml",
                                             {"title": pm.title, "composer": pm.composer})
        if xml is not None:
            print(f"[lecture] {rd.vec_msg}", file=sys.stderr)
        else:
            print(f"[lecture] {rd.vec_msg} -> reconnaissance optique (OMR)", file=sys.stderr)
    if xml is None:
        xml = to_musicxml(src, outdir / "_omr", engine, dpi_omr, prepare=prepare_image, interline=interline,
                          auto_install=auto_install)
    rd.xml = xml
    if xml != src and ext in _IMG_SUFFIXES and not xml.name.endswith("_vectoriel.musicxml"):
        # l'OMR peut ecarter un systeme entier : on le detecte en comparant avec la page, puis on le relit
        try:
            from .omrfix import recover_lost_systems
            fix = recover_lost_systems(xml, outdir / "_omr")
            if fix is not None:
                rd.fix_msgs = fix.messages
                if fix.lost or fix.leading:
                    rd.xml = fix.xml
                    rd.recovered = fix.lost
                    rd.leading_rec = fix.leading
        except Exception as e:                                   # ne jamais bloquer la conversion pour cela
            diag.swallowed("recuperation des systemes perdus", e)
            print(f"[omr] verification des systemes ignoree : {e}", file=sys.stderr)
    if rd.xml != src:
        kept = outdir / (f"{base}.mxl" if rd.xml.suffix.lower() == ".mxl" else f"{base}.musicxml")
        kept.write_bytes(rd.xml.read_bytes())
        rep.outputs["musicxml"] = kept
    return rd


def _resolve_transpose(transpose, xml: Path, audio_info, *, clavier, keyboards_file, rh_part, lh_part, time_sig):
    """Retourne (transposition en demi-tons, note d'information eventuelle)."""
    auto_note = ""
    if transpose is None:
        transpose = "auto" if audio_info is not None else 0          # enregistrement : on cherche la tonalite jouable
    if isinstance(transpose, str):
        if transpose.strip().lower() == "auto":
            from .transposition import best_transposition
            k, table = best_transposition(xml, clavier=clavier, keyboards_file=keyboards_file, rh_index=rh_part,
                                          lh_index=lh_part, time_sig=time_sig)
            if k:
                auto_note = (f"Transposition automatique de {k:+d} demi-ton(s) pour jouer sur ce clavier "
                             f"(cout de jouabilite {table[0]:.0f} -> {table[k]:.0f}) : la tablature sonne donc {abs(k)} demi-ton(s) "
                             f"{'plus haut' if k > 0 else 'plus bas'} que l'original ; forcer --transpose 0 pour ne pas transposer.")
            transpose = k
        else:
            transpose = int(transpose)
    return transpose, auto_note


def _enrich_piece(piece, src: Path, rd: _Read, outdir: Path, rep: Report, *, title, subtitle, composer, tempo) -> None:
    """Complete la piece analysee : infos audio, accords lus par OCR, titre/auteur, tempo."""
    ext = src.suffix.lower()
    xml = rd.xml
    piece.chords_reliable = xml.name.endswith("_vectoriel.musicxml")
    ai = rd.audio_info
    if ai is not None:
        if not title and ai.title:
            piece.title, piece.title_found = ai.title, True
        if ai.artist and not piece.poet:
            piece.poet = f"Enregistrement : {ai.artist}"
        for msg in ai.infos + ai.notes:
            piece.warn(msg)
        if ai.unreliable:
            piece.warn(ai.unreliable)
            rep.unreliable = ai.unreliable
        rd.extra_stats.update({"audio_moteur": ai.engine, "audio_notes": ai.n_notes,
                               "audio_tempo_noire": round(ai.bpm_quarter), "audio_tonalite": ai.key})
    for msg in rd.fix_msgs:
        piece.warn(msg)
    if ext in _IMG_SUFFIXES and not piece.chords_reliable:
        # texte en contours ou image : l'OMR rate souvent des accords -> lecture complementaire par OCR de la bande,
        # placee d'apres les mesures que l'OMR a lui-meme lues (fichier .omr)
        from .chordocr import merge_into_piece, ocr_chords
        res = ocr_chords(src) if ext == ".pdf" else None      # PDF : portees vectorielles = geometrie exacte
        if res is None or res[1] != len(piece.measures):
            geo = None
            try:
                from .omrfix import omr_geometry
                geo = omr_geometry(outdir / "_omr", rd.recovered, rd.leading_rec)
            except Exception as e:
                diag.swallowed("geometrie OMR pour l'OCR des accords", e)
            if geo is not None:
                res = ocr_chords(src, geo)
        if res:
            for msg in merge_into_piece(piece, res[0], res[1]):
                piece.warn(msg)
    # titre / auteur : pour un PDF, le texte du PDF (exact) prime sur l'OCR ; sinon on complete
    if ext == ".pdf":
        from .metadata import from_pdf
        pm = from_pdf(src)
        exact = pm.source == "texte du PDF"
        if not title and pm.title and (exact or not piece.title_found):
            piece.title, piece.title_found = pm.title, True
        if exact:
            piece.subtitle = pm.subtitle or piece.subtitle
            piece.poet = pm.poet or piece.poet
            if not composer and pm.composer:
                piece.composer = pm.composer
        elif not piece.composer and pm.composer:
            piece.composer = pm.composer
    if subtitle:
        piece.subtitle = subtitle
    from .tempo import default_tempo, parse_tempo, read_tempo
    if shutil.which("tesseract") is None and ext in _IMG_SUFFIXES:
        piece.warn("tesseract est absent : le tempo et les accords manquants ne seront pas lus dans l'image "
                   "(installation : sudo apt install tesseract-ocr).")
    if tempo:
        piece.tempo, piece.tempo_found = parse_tempo(tempo), True
    elif not piece.tempo_found and ext in _IMG_SUFFIXES and shutil.which("tesseract") is not None:
        try:
            found = read_tempo(src)                                # figure de note + nombre, lus dans l'image (necessite tesseract)
        except ImportError:                                        # scipy/scikit-image absents (cas de l'app Android)
            found = None
        if found:
            unit, bpm, others = found
            piece.tempo, piece.tempo_found = f"{unit}={bpm}", True
            if others:
                piece.warn(f"Tempo lu dans la partition : {unit}={bpm} (autres lectures : {', '.join(map(str, others))}) - a verifier.")
    if not tempo and not piece.tempo_found and piece.tempo == "4=100":
        piece.tempo = default_tempo(piece.time_sig)
        piece.warn(f"Tempo non lu dans la partition : valeur par defaut {piece.tempo} pour {piece.time_sig} (option --tempo pour le fixer).")


def _export_tef(piece, sol, outdir: Path, base: str, rep: Report) -> None:
    """Ecrit le .tef ; une erreur ici ne bloque jamais la tablature (visible avec --debug)."""
    try:
        from .tef import build_tef
        data, st = build_tef(piece, sol)
        tef_path = outdir / f"{base}.tef"
        tef_path.write_bytes(data)
        rep.outputs["tef"] = tef_path
        msg = "Export TablEdit (.tef) : melodie en P/T et basses calibrees sur TablEdit."
        if st["bouton_inatteignable"] or st["bouton_different"] or st["accords_tronques"]:
            msg += (f" Hors table TablEdit : {st['bouton_inatteignable']} bouton(s) inatteignable(s) (non ecrits), "
                    f"{st['bouton_different']} etiquette(s) differente(s) (3e rangee), "
                    f"{st['accords_tronques']} note(s) d'accord de main droite non ecrite(s).")
        if st.get("accords_doubles"):
            msg += (f" {st['accords_doubles']} accord(s) double(s) (ex. a+f) : seul le 1er bouton de main gauche est "
                    f"ecrit dans le TEF (la tablature PDF les indique tous).")
        if st["approximations"]:
            msg += f" {st['approximations']} duree(s) pointee(s)/triolet arrondie(s)."
        sol.notes.append(msg)
    except Exception as e:  # l'export TEF ne doit jamais bloquer la tablature
        diag.swallowed("export TablEdit", e)
        sol.notes.append(f"Export TEF impossible : {e}")


def _assess_reliability(src: Path, piece, sol, rd: _Read, rep: Report) -> None:
    """Detecte une lecture OMR douteuse (mesures corrigees, ou lecture qui s'arrete en route)."""
    ext = src.suffix.lower()
    xml = rd.xml
    bad = set()
    for w in piece.warnings:
        mm = re.match(r"Mesure (\d+)", w)
        if mm and any(k in w for k in ("corrigees", "trop longue", "fusionnees", "incomplete", "triolet", "aberrante",
                                       "superposees", "main gauche plus longue")):
            bad.add(int(mm.group(1)))
    if ext in _XML_SUFFIXES or rd.audio_info is not None or not piece.measures:
        return
    ratio = len(bad) / len(piece.measures)
    # couverture : mesures lues / mesures visibles (barres de mesure du PDF) - detecte une lecture qui s'arrete en route
    vis = None
    if ext == ".pdf" and not xml.name.endswith("_vectoriel.musicxml"):
        try:
            from .pdfvec import count_visible_measures
            vis = count_visible_measures(src)
        except Exception as e:
            diag.swallowed("comptage des mesures visibles", e)
    read = len(piece.measures)
    if vis:
        rd.extra_stats["mesures_visibles_dans_le_pdf"] = vis
    if vis and vis - read >= 3 and read < 0.75 * vis:
        n_notes = sum(1 for it in piece.items if it.kind == "note" and not it.grace)
        msg = (f"LECTURE OMR PEU FIABLE : seulement {read} mesure(s) lue(s) sur environ {vis} visibles dans le PDF "
               f"({n_notes} notes). La tablature est incomplete : verifiez le .musicxml produit (MuseScore), essayez "
               f"--omr both, ou fournissez la partition en MusicXML.")
        sol.notes.insert(0, msg)
        rep.unreliable = msg
    elif ratio >= 0.3:
        msg = (f"LECTURE OMR PEU FIABLE : {len(bad)} mesure(s) sur {len(piece.measures)} ont du etre "
               f"corrigees ou sont suspectes. Verifiez le .musicxml produit (MuseScore) avant "
               f"de vous fier a cette tablature.")
        sol.notes.insert(0, msg)
        rep.unreliable = msg
    elif bad:
        sol.notes.append(f"{len(bad)} mesure(s) sur {len(piece.measures)} suspectes (voir avertissements).")


def convert(src: str | Path, outdir: str | Path, *, engine: str = "auto", clavier: str = "auto",
            lh_mode: str = "motif", motif: Optional[int] = None, auto_harmony: bool = True,
            transpose=0, title: Optional[str] = None, subtitle: str = "",
            composer: Optional[str] = None, bars_per_line: int = 4, dpi: int = 150,
            formats=("pdf", "png"), tagline: str = "", keyboards_file: Optional[str] = None,
            rh_part: int = 0, lh_part: Optional[int] = None, export_keyboard: bool = True,
            dpi_omr: int = 300, time_sig: Optional[str] = None,
            export_tef: bool = True, interline: float = 18.0,
            prepare_image: bool = True, auto_install: bool = True, vector: bool = True,
            tempo: Optional[str] = None, audio_opts=None) -> Report:
    src, outdir = Path(src), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rep = Report()
    base = src.stem

    rd = _read_source(src, outdir, base, rep, engine=engine, dpi_omr=dpi_omr, prepare_image=prepare_image,
                      interline=interline, auto_install=auto_install, vector=vector, time_sig=time_sig,
                      tempo=tempo, audio_opts=audio_opts)
    xml = rd.xml
    transpose, auto_note = _resolve_transpose(transpose, xml, rd.audio_info, clavier=clavier, keyboards_file=keyboards_file,
                                              rh_part=rh_part, lh_part=lh_part, time_sig=time_sig)
    piece = analyze(xml, transpose=transpose, title=title, composer=composer,
                    rh_index=rh_part, lh_index=lh_part, time_sig=time_sig)
    _enrich_piece(piece, src, rd, outdir, rep, title=title, subtitle=subtitle, composer=composer, tempo=tempo)
    if auto_note:
        piece.warn(auto_note)

    sol = solve(piece, Options(clavier=clavier, lh_mode=lh_mode, motif=motif, auto_harmony=auto_harmony,
                               keyboards_file=keyboards_file))
    tab = generate_tab(sol, bars_per_line=bars_per_line, with_bass=lh_mode != "none")

    txt = outdir / f"{base}.tab.txt"
    txt.write_text(tab.text, encoding="utf8")
    rep.outputs["tablature"] = txt
    kb_name = "loffet_" + sol.keyboard.key
    dtb = outdir / f"{base}.dtb"
    dtb.write_text(build_dtb(tab, piece, kb_name, title=piece.title, subtitle=piece.subtitle,
                             composer=piece.composer, poet=piece.poet), encoding="utf8")
    rep.outputs["dtb"] = dtb
    if export_keyboard:
        kfiles = export_tabliato_keyboard(sol.keyboard, outdir / "tabliato_clavier", kb_name)
        rep.outputs["clavier_tabliato"] = kfiles["assemblage"].parent
    if export_tef:
        _export_tef(piece, sol, outdir, base, rep)

    res = render(tab.text, sol.keyboard, time_sig=piece.time_sig,
                 motif_number=tab.motif_number if tab.motif_number >= 0 else None, outdir=outdir,
                 basename=base, title=piece.title, subtitle=piece.subtitle, composer=piece.composer, poet=piece.poet,
                 tempo=piece.tempo, key=piece.key_lily, formats=formats, dpi=dpi, tagline=tagline)
    rep.outputs["ly"] = res.ly
    if res.pdf:
        rep.outputs["pdf"] = res.pdf
    if res.pngs:
        rep.outputs["png"] = res.pngs

    _assess_reliability(src, piece, sol, rd, rep)
    _prune_empty_dirs(outdir)                                    # _omr / _audio restes vides : pas de dossier fantome
    if rd.vec_msg and xml.name.endswith("_vectoriel.musicxml"):
        sol.notes.insert(0, rd.vec_msg[0].upper() + rd.vec_msg[1:] + " (pas d'OMR : notes et rythmes exacts).")
    rep.keyboard = sol.keyboard.name
    rep.solution = sol
    rep.stats = {**sol.stats, **rd.extra_stats}
    rep.notes = list(dict.fromkeys(sol.notes + piece.warnings))
    rep.notes.insert(0, f"Main gauche : {piece.lh_source}.")
    if getattr(piece, "lh_ignored", ""):
        rep.notes.insert(1, piece.lh_ignored[0].upper() + piece.lh_ignored[1:] + ".")
    return rep


# ------------------------------------------------------------------------------------------------ analyse des arguments
_VISIBLE = {"source", "sortie", "avance", "version", "debut", "fin", "ecoute", "diagnostic", "debug", "oui", "recursif", "danse", "voix"}
_SCORE_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".musicxml", ".mxl", ".xml", ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus")
_FOLDER_SUFFIXES = tuple(s for s in _SCORE_SUFFIXES if s != ".xml")    # dans un dossier, « .xml » est trop ambigu (tout XML n'est pas une partition)
_FORMATS = ("pdf", "png", "ly")


def build_parser(show_all: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="accordeon-tab",
        description="Convertit une partition (PDF, PNG, JPG, MusicXML) ou un enregistrement (MP3, WAV, FLAC...) en tablature pour accordeon diatonique Sol/Do.\n"
                    "Tout est automatique : tempo, accords, mesures, reprises. Les resultats (PDF, PNG, TablEdit...) sont ecrits\n"
                    "a cote de la partition, dans un dossier <nom>_tablature.",
        epilog="Exemples :\n  accordeon-tab partition.pdf\n  accordeon-tab /chemin/vers/un/dossier\n"
               "  accordeon-tab --diagnostic        (verifie LilyPond, Java, Audiveris, tesseract, ffmpeg)\n"
               "Options expertes : accordeon-tab --avance\n"
               "Code de sortie : 0 = tout est converti ; 1 = au moins un fichier a echoue (les autres sont traites) ; 2 = mauvais usage.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", nargs="*", help="une ou plusieurs partitions (.pdf .png .jpg .musicxml .mxl) ou enregistrements (.mp3 .wav .flac .m4a .ogg), ou un dossier")
    p.add_argument("-o", "--sortie", default=None,
                   help="dossier PARENT des resultats (defaut : a cote de chaque partition) ; chaque partition ecrit dans <sortie>/<nom>_tablature")
    p.add_argument("--recursif", "-r", action="store_true", help="avec un dossier : parcourt aussi les sous-dossiers")
    p.add_argument("--avance", action="store_true", help="affiche toutes les options expertes")
    p.add_argument("--diagnostic", action="store_true", help="verifie LilyPond, Java, Audiveris, tesseract, ffmpeg... et quitte")
    p.add_argument("--debug", action="store_true", help="affiche les traces completes et les erreurs normalement ignorees")
    p.add_argument("--oui", action="store_true", help="repond « oui » aux demandes de telechargement/installation (sinon : question posee)")
    p.add_argument("--omr", default="auto", choices=["auto", "audiveris", "andromr", "both"],
                   help="moteur OMR : auto = Audiveris (homr/Andromr, s'il est present, n'est essaye que si le resultat est mauvais ; seul moteur sur Android) ; both = compare toujours")
    p.add_argument("--clavier", default="auto",
                   help="auto | 2 | 3 | nom d'un clavier de claviers.json (defaut : auto = 2 rangs, 3 rangs si besoin)")
    p.add_argument("--claviers-json", default=None, help="fichier JSON de cartographie personnalise")
    p.add_argument("--basses", default="motif", choices=["motif", "explicite", "aucune"],
                   help="motif : basses/accords selon le motif de la mesure ; explicite : rythme exact de la main "
                        "gauche ecrite ; aucune : main droite seule")
    p.add_argument("--motif", type=int, default=None,
                   help="numero de motif Tabliato (ex. 3 = B a a en 3 temps, 22 = B a B a). Defaut : selon la mesure")
    p.add_argument("--pas-d-harmonisation", action="store_true",
                   help="ne pas harmoniser automatiquement si la partition n'a pas de main gauche")
    p.add_argument("--mesure", default=None, metavar="N/D",
                   help="force la signature rythmique (ex. 3/4, 9/8). Utile si l'OMR n'en a pas detecte (l'OMR n'en detecte pas toujours)")
    p.add_argument("--interligne", type=float, default=18.0,
                   help="interligne cible (px) de l'image envoyee a l'OMR (defaut 18 ; Audiveris lit mal au-dela de ~25)")
    p.add_argument("--sans-lecture-vectorielle", action="store_true",
                   help="ne pas lire directement les PDF a police musicale (forcer l'OMR)")
    p.add_argument("--omr-brut", action="store_true", help="envoyer l'image telle quelle a l'OMR (sans mise a l'echelle)")
    p.add_argument("--sans-tef", action="store_true", help="ne pas produire le fichier TablEdit (.tef)")
    p.add_argument("--transpose", default=None, metavar="N|auto",
                   help="transposition en demi-tons, ou 'auto' (cherche la tonalite la plus jouable ; defaut pour l'audio, 0 sinon)")
    p.add_argument("--tempo", default=None, metavar="BPM",
                   help="tempo : 110, 4=110, 8=160 ou 4.=60 (sinon lu dans la partition, sinon 100)")
    p.add_argument("--debut", default=None, metavar="M:SS", help="audio : debut de l'extrait a transcrire (ex. 0:12)")
    p.add_argument("--fin", default=None, metavar="M:SS", help="audio : fin de l'extrait (ex. 1:05)")
    p.add_argument("--ecoute", action="store_true",
                   help="audio : ecrit un fichier de controle (stereo : enregistrement a gauche, melodie transcrite + temps a droite)")
    p.add_argument("--audio-moteur", default="auto", choices=["auto", "basic-pitch", "pyin"],
                   help="audio : moteur de detection des notes (basic-pitch = defaut, pyin = leger, monophonique)")
    p.add_argument("--quantifier", default="auto", choices=["auto", "binaire", "ternaire"],
                   help="audio : grille rythmique (binaire = doubles-croches, ternaire = triolets)")
    p.add_argument("--danse", default=None, choices=_danse_names(),
                   help="audio : indice de style (impose mesure et grille, corrige une battue d'un facteur 2) ; sinon la danse probable est proposee dans le rapport")
    p.add_argument("--voix", action="store_true",
                   help="audio : enregistrement CHANTE (une seule ligne) : pYIN, notes coupees aux attaques, debuts recales sur l'attaque ; conseille avec --mesure 3/4 (ou 6/4, 2/4)")
    p.add_argument("--boucles", default="auto", choices=["auto", "non"],
                   help="audio : consensus sur les phrases rejouees (auto = vote note par note entre les passes ; non = transcription brute)")
    p.add_argument("--verifier", action="store_true", help="audio : 2e detecteur (pYIN) pour donner une confiance a chaque note (plus lent)")
    p.add_argument("--sans-cache", action="store_true", help="audio : ne pas reutiliser la detection deja faite pour ce fichier")
    p.add_argument("--vider-cache", action="store_true", help="audio : supprime le cache de detection et quitte")
    p.add_argument("--duree-max", type=float, default=15.0, metavar="MIN",
                   help="audio : duree maximale acceptee sans --debut/--fin (defaut 15 min ; 0 = aucune limite)")
    p.add_argument("--audio-reglage", action="append", default=[], metavar="CLE=VALEUR",
                   help="audio : seuils (onset_thr, frame_thr, min_len_ms ; split_db = coupure des notes en mode voix, 4 par defaut, 6-8 = moins de coupures ; grille_fine=1 : toutes les notes a la demi-case, moins de decalage)")
    p.add_argument("--installer-audio", action="store_true",
                   help="installe les composants de l'option audio (dans un environnement virtuel, apres accord) et quitte")
    p.add_argument("--titre", default=None)
    p.add_argument("--sous-titre", default="")
    p.add_argument("--compositeur", default=None)
    p.add_argument("--mesures-par-ligne", type=int, default=4, help="0 = pas de saut de ligne automatique")
    p.add_argument("--dpi", type=int, default=150, help="resolution du PNG")
    p.add_argument("--format", default="pdf,png", help="pdf, png, ly (separes par des virgules ; 'ly' seul = ne generer que le code)")
    p.add_argument("--portee-droite", type=int, default=0, help="indice de la partie main droite (defaut 0)")
    p.add_argument("--portee-gauche", type=int, default=None, help="indice de la partie main gauche (defaut 1)")
    p.add_argument("--tagline", default="", help="texte de bas de page")
    p.add_argument("--export-notes", action="store_true",
                   help="affiche la cartographie 'note -> boutons' du clavier choisi (JSON) et quitte")
    p.add_argument("--sans-installation", action="store_true", help="ne rien telecharger ni installer (sinon : une question est posee avant tout telechargement)")
    p.add_argument("--liste-claviers", action="store_true", help="liste les claviers disponibles et quitte")
    p.add_argument("--version", action="version", version=f"accordeon-tab {__version__}")
    if not show_all:
        for a in p._actions:
            if a.dest not in _VISIBLE and a.dest != "help":
                a.help = argparse.SUPPRESS
    return p


def _danse_names() -> List[str]:
    from .audio.danse import names
    return names()


_REGLAGES = {"onset_thr": float, "frame_thr": float, "min_len_ms": float, "split_db": float, "grille_fine": float}


def parse_reglages(items: List[str]) -> dict:
    """['onset_thr=0.4'] -> {'onset_thr': 0.4} ; toute cle inconnue ou valeur illisible est une erreur (jamais ignoree)."""
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or k.strip() not in _REGLAGES:
            raise ValueError(f"--audio-reglage {it!r} : attendu CLE=VALEUR avec CLE parmi {', '.join(_REGLAGES)}")
        try:
            out[k.strip()] = _REGLAGES[k.strip()](v)
        except ValueError:
            raise ValueError(f"--audio-reglage {it!r} : valeur non numerique") from None
    return out


def _audio_settings(items: List[str]) -> dict:
    """Reglages de --audio-reglage -> champs d'AudioOptions (`grille_fine` est un booleen, `split_db` s'appelle ainsi dans les options)."""
    d = parse_reglages(items)
    if "grille_fine" in d:
        d["grid_fine"] = bool(d.pop("grille_fine"))
    return d


def _audio_options(args):
    from .audio import AudioOptions
    from .audio.io import parse_time
    return AudioOptions(start=parse_time(args.debut), end=parse_time(args.fin), engine=args.audio_moteur,
                        quantize=args.quantifier, listen=args.ecoute, voix=args.voix, danse=args.danse, loops=args.boucles, verify=args.verifier,
                        cache=not args.sans_cache, max_minutes=args.duree_max, **_audio_settings(args.audio_reglage))


def parse_formats(value: str) -> tuple:
    """« pdf,png » -> ('pdf', 'png'). Toute valeur inconnue est une erreur (elle n'est plus ignoree en silence)."""
    toks = [t.strip().lower() for t in value.split(",") if t.strip()]
    unknown = [t for t in toks if t not in _FORMATS]
    if unknown or not toks:
        raise ValueError(f"--format : valeur(s) inconnue(s) {unknown or [value]} ; valeurs admises : {', '.join(_FORMATS)}")
    return tuple(t for t in toks if t in ("pdf", "png"))


def _expand_sources(raw: List[str], recursive: bool = False) -> List[Path]:
    """Fichiers et dossiers -> liste de partitions. Un dossier est parcouru a plat (ou en profondeur avec `recursive`) ;
    les dossiers de resultats `*_tablature` et les .xml (trop ambigus) sont ignores ; un fichier cite explicitement est toujours pris."""
    out: List[Path] = []
    for r in raw:
        pth = Path(r).expanduser()
        if pth.is_dir():
            it = pth.rglob("*") if recursive else pth.iterdir()
            for f in sorted(it):
                rel_dirs = f.relative_to(pth).parts[:-1]
                if (f.is_file() and f.suffix.lower() in _FOLDER_SUFFIXES and not f.parent.name.endswith("_tablature")
                        and not any(d.endswith("_tablature") or d.startswith(".") for d in rel_dirs)):
                    out.append(f)
        else:
            out.append(pth)
    return out


def plan_outputs(sources: List[Path], sortie: Optional[str]) -> Dict[Path, Path]:
    """Dossier de resultats de chaque source : <sortie ou dossier de la source>/<nom>_tablature.

    Deux sources de meme nom dans le meme dossier (Nina.pdf et Nina.musicxml) recevraient le meme dossier et
    s'ecraseraient : elles sont alors distinguees par leur extension (Nina_pdf_tablature, Nina_musicxml_tablature).
    """
    def parent(s: Path) -> Path:
        return Path(sortie).expanduser() if sortie else s.resolve().parent
    groups: Dict[tuple, List[Path]] = {}
    for s in sources:
        groups.setdefault((str(parent(s)).lower(), s.stem.lower()), []).append(s)
    plan: Dict[Path, Path] = {}
    for members in groups.values():
        for s in members:
            name = f"{s.stem}_tablature" if len(members) == 1 else f"{s.stem}_{s.suffix.lstrip('.').lower()}_tablature"
            plan[s] = parent(s) / name
    return plan


_INFO = ("Lecture audio", "Lecture vectorielle", "Export TablEdit", "Motif de basses", "Clef avec", "Main gauche",
         "Tempo lu", "Renvoi(s) lu(s)")
_INFO_CONTAINS = ("accord mineur sans bouton mineur", "bouton d'extremite", "accord(s) lu(s) par OCR")


def _is_info(n: str) -> bool:
    return n.startswith(_INFO) or any(k in n for k in _INFO_CONTAINS)


def _print_report(src: Path, rep: Report, out: Path) -> None:
    n = rep.stats.get("mesures", "?")
    print(f"{src.name} : {n} mesures, clavier {rep.keyboard}")
    pdf = next((f for k, v in rep.outputs.items() for f in (v if isinstance(v, list) else [v]) if str(f).endswith(".pdf")), None)
    print(f"  Resultat : {pdf or out}")
    if rep.unreliable:
        print(f"  /!\\ {rep.unreliable}")
    notes = [n_ for n_ in rep.notes if not _is_info(n_) and n_ != rep.unreliable]
    if notes:
        print("  A verifier :")
        for n_ in notes[:5]:
            print(f"   - {n_}")
        if len(notes) > 5:
            print(f"   ({len(notes) - 5} autre(s) remarque(s) dans {out / 'rapport.txt'})")
    try:                                                          # rapport complet, toujours ecrit
        lines = [f"{src.name}", f"Clavier : {rep.keyboard}"] + [f"  {k} : {v}" for k, v in rep.stats.items()] + \
                [f"- {n_}" for n_ in rep.notes] + ["Fichiers :"] + \
                [f"  [{k}] {f}" for k, v in rep.outputs.items() for f in (v if isinstance(v, list) else [v])]
        (out / "rapport.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as e:
        diag.swallowed("ecriture de rapport.txt", e)


def _prune_empty_dirs(root: Path) -> None:
    """Supprime les sous-dossiers de travail vides (_omr, _audio...) laisses par une conversion ratee."""
    try:
        for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                d.rmdir()
            except OSError:
                pass
    except OSError:
        pass


def write_failure_report(src: Path, out: Path, exc: BaseException) -> Optional[Path]:
    """Ecrit rapport.txt avec l'erreur et sa trace complete (le dossier ne reste donc jamais vide) ; None si impossible."""
    try:
        out.mkdir(parents=True, exist_ok=True)
        _prune_empty_dirs(out)
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        text = (f"{src.name}\nECHEC DE LA CONVERSION\n\nErreur : {type(exc).__name__}: {exc}\n\n"
                f"Trace complete (a joindre a un signalement) :\n{tb}")
        rp = out / "rapport.txt"
        rp.write_text(text, encoding="utf-8")
        return rp
    except OSError:
        return None


_EXPECTED = (OMRError, RenderError, AudioError, InstallRefused, KeyboardError, ValueError, KeyError)


def run_batch(sources: List[Path], plan: Dict[Path, Path], convert_kwargs: dict) -> int:
    """Convertit chaque source ; une erreur (meme inattendue) n'arrete pas le lot. Retourne 0, ou 1 si au moins un echec."""
    n_fail = 0
    status = 0
    for src in sources:
        if not src.exists():
            print(f"Fichier introuvable : {src}", file=sys.stderr)
            status = 2
            continue
        out = plan[src]
        try:
            rep = convert(src, out, **convert_kwargs)
        except _EXPECTED as e:
            n_fail += 1
            rp = write_failure_report(src, out, e)
            print(f"Erreur ({src.name}) : {e}", file=sys.stderr)
            if rp:
                print(f"  Detail : {rp}", file=sys.stderr)
            if diag.is_debug():
                traceback.print_exc()
            continue
        except Exception as e:                                    # noqa: BLE001 - volontaire : un fichier fautif ne doit pas arreter le lot
            n_fail += 1
            rp = write_failure_report(src, out, e)
            print(f"Erreur inattendue ({src.name}) : {type(e).__name__}: {e}", file=sys.stderr)
            if rp:
                print(f"  Trace complete ecrite dans {rp}", file=sys.stderr)
            if diag.is_debug():
                traceback.print_exc()
            continue
        _print_report(src, rep, out)
    if n_fail:
        print(f"\n{n_fail} fichier(s) en echec sur {len(sources)} (les autres ont ete traites).", file=sys.stderr)
        return max(status, 1)
    return status


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--avance" in argv:
        build_parser(show_all=True).print_help()
        return 0
    parser = build_parser()
    args = parser.parse_args(argv)
    diag.set_debug(args.debug)
    if not args.debug:                                            # bruit des bibliotheques PDF sur un fichier abime
        for name in ("pypdf", "pdfminer", "pdfplumber"):
            logging.getLogger(name).setLevel(logging.ERROR)
    from . import setup_tools
    setup_tools.set_assume_yes(True if args.oui else (False if args.sans_installation else None))
    if args.diagnostic:
        from .diagnostic import print_checks, run_checks
        return print_checks(run_checks())
    if args.installer_audio:
        ok = setup_tools.install_audio()
        print("Composants audio : " + ("prets" if ok else "INSTALLATION INCOMPLETE (voir les messages ci-dessus)"))
        return 0 if ok else 1
    if args.vider_cache:
        from .audio.cache import clear
        print(f"Cache audio vide : {clear()} fichier(s) supprime(s).")
        return 0
    if args.liste_claviers:
        try:
            for k in available_keyboards(args.claviers_json):
                print(k)
        except KeyboardError as e:
            print(f"Erreur : {e}", file=sys.stderr)
            return 1
        print("Moteurs OMR detectes :", ", ".join(available_engines()) or "aucun")
        if "andromr" in available_engines():
            from homr import models
            print("homr (Andromr) :", "modeles OK" if not models.missing() else "MODELES A TELECHARGER : " + ", ".join(models.missing()))
        return 0
    if args.export_notes:
        key = {"auto": None, "2": "2_rangs_8_basses", "3": "3_rangs_12_basses"}.get(args.clavier, args.clavier)
        try:
            print(json.dumps(load_keyboard(key, args.claviers_json).export_note_map(), indent=2, ensure_ascii=False))
        except KeyboardError as e:
            print(f"Erreur : {e}", file=sys.stderr)
            return 1
        return 0
    if not args.source:
        parser.print_help()
        return 2
    try:
        fmts = parse_formats(args.format)
    except ValueError as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2
    sources = _expand_sources(args.source, args.recursif)
    if not sources:
        print("Aucune partition trouvee.", file=sys.stderr)
        return 2
    try:
        audio_opts = _audio_options(args)
    except (ValueError, AudioError) as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 2
    kwargs = dict(engine=args.omr, clavier=args.clavier,
                  lh_mode={"motif": "motif", "explicite": "explicit", "aucune": "none"}[args.basses],
                  motif=args.motif, auto_harmony=not args.pas_d_harmonisation, transpose=args.transpose,
                  title=args.titre, subtitle=args.sous_titre, composer=args.compositeur,
                  bars_per_line=args.mesures_par_ligne, dpi=args.dpi, formats=fmts,
                  tagline=args.tagline, keyboards_file=args.claviers_json,
                  rh_part=args.portee_droite, lh_part=args.portee_gauche, time_sig=args.mesure,
                  export_tef=not args.sans_tef, interline=args.interligne,
                  prepare_image=not args.omr_brut, auto_install=not args.sans_installation,
                  vector=not args.sans_lecture_vectorielle, tempo=args.tempo, audio_opts=audio_opts)
    return run_batch(sources, plan_outputs(sources, args.sortie), kwargs)


if __name__ == "__main__":
    sys.exit(main())
