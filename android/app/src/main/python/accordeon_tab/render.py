"""Rendu : texte de tablature -> .ly -> LilyPond -> PDF / PNG (+ fichiers annexes Tabliato)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import diag
from .keyboard import Keyboard
from .tab2ly import fill_template, transpile


class RenderError(RuntimeError):
    pass


def find_lilypond() -> str:
    env = os.environ.get("LILYPOND")
    if env and Path(env).exists():
        return env
    exe = shutil.which("lilypond")
    if exe:
        return exe
    for cand in (r"C:\Program Files (x86)\LilyPond\usr\bin\lilypond.exe",
                 r"C:\Program Files\LilyPond\usr\bin\lilypond.exe",
                 "/Applications/LilyPond.app/Contents/Resources/bin/lilypond",
                 "/usr/local/bin/lilypond"):
        if Path(cand).exists():
            return cand
    import platform
    system = platform.system()
    if system == "Windows":
        how = "Installez LilyPond depuis https://lilypond.org (ou, dans WSL2 : sudo apt update && sudo apt install lilypond)."
    elif system == "Darwin":
        how = "Installation : brew install lilypond (ou https://lilypond.org)."
    else:
        how = "Installation : sudo apt update && sudo apt install lilypond (le « update » est necessaire sur une installation neuve)."
    raise RenderError("LilyPond est introuvable : il est necessaire pour dessiner le PDF/PNG de la tablature. " + how +
                      " Sinon, definissez la variable d'environnement LILYPOND avec le chemin de l'executable. "
                      "Le fichier .tab.txt (et .ly) a quand meme ete ecrit : il suffit de relancer apres l'installation.")


def lilypond_timeout() -> int:
    """Delai maximal (s) d'une execution de LilyPond ; reglable par ACCORDEON_TAB_TIMEOUT_LILYPOND."""
    try:
        return max(1, int(os.environ.get("ACCORDEON_TAB_TIMEOUT_LILYPOND", 600)))
    except ValueError:
        return 600


def _run_lilypond(cmd: List[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=lilypond_timeout())
    except subprocess.TimeoutExpired as e:
        raise RenderError(f"LilyPond n'a pas termine en {lilypond_timeout() // 60} min : abandon (partition tres longue ou programme bloque ; "
                          f"delai reglable par la variable ACCORDEON_TAB_TIMEOUT_LILYPOND, en secondes). "
                          f"Le fichier .ly est conserve.") from e
    except OSError as e:
        raise RenderError(f"LilyPond n'a pas pu etre lance ({e}).") from e


def output_pngs(outdir: Path, basename: str) -> List[Path]:
    """Les PNG de CE rendu : `<nom>.png` ou `<nom>-page<N>.png` exactement (ni fichiers voisins, ni caracteres [ ] mal interpretes)."""
    pat = re.compile("^" + re.escape(basename) + r"(?:-page(\d+))?\.png$")
    found = [(int(m.group(1) or 1), f) for f in outdir.iterdir() if f.is_file() and (m := pat.match(f.name))]
    return [f for _, f in sorted(found, key=lambda t: t[0])]                 # page 1 = <nom>.png, puis -page2, -page10...


def _own_midis(outdir: Path, basename: str) -> List[Path]:
    pat = re.compile("^" + re.escape(basename) + r"(-\d+)?\.midi?$")
    return [f for f in outdir.iterdir() if f.is_file() and pat.match(f.name)]


@dataclass
class RenderResult:
    ly: Path
    pdf: Optional[Path] = None
    pngs: List[Path] = field(default_factory=list)
    log: str = ""


def render(tab_text: str, kb: Keyboard, *, time_sig: str, motif_number: Optional[int], outdir: Path,
           basename: str, title: str = "", subtitle: str = "", composer: str = "", poet: str = "", tagline: str = "",
           tempo: str = "4=100", key: str = "c \\major", formats=("pdf", "png"), dpi: int = 150,
           keep_midi: bool = False, police_size: int = 0) -> RenderResult:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tr = transpile(tab_text, kb, time_sig, motif_number)
    code = fill_template(tr, title=title, subtitle=subtitle, composer=composer, poet=poet, tagline=tagline,
                         tempo=tempo, time_sig=time_sig, key=key, cadb=True, police_size=police_size)
    ly = outdir / f"{basename}.ly"
    ly.write_text(code, encoding="utf8")
    res = RenderResult(ly=ly)
    if not formats:
        return res

    cmd = [find_lilypond(), "-dno-point-and-click", "-o", str(outdir / basename)]
    if "pdf" in formats:
        cmd.append("--pdf")
    if "png" in formats:
        cmd += ["--png", f"-dresolution={dpi}"]
    cmd.append(str(ly))
    proc = _run_lilypond(cmd)
    res.log = proc.stderr
    pdf = outdir / f"{basename}.pdf"
    pngs = output_pngs(outdir, basename)
    if proc.returncode != 0 and not pdf.exists() and not pngs:
        tail = "\n".join(proc.stderr.splitlines()[-25:])
        raise RenderError(f"LilyPond a echoue sur {ly.name} (code {proc.returncode}). Dernieres lignes du journal :\n{tail}\n"
                          f"Le fichier {ly} est conserve : le relire permet de localiser la mesure en cause "
                          f"(numero de ligne indique ci-dessus). Si c'est une erreur de syntaxe, signalez-la avec ce fichier.")
    if pdf.exists() and _last_page_is_blank(pdf) and "oddFooterMarkup" not in code:
        # LilyPond repousse le pied de page (tagline) sur une page vide quand la derniere page est pleine : on le reserve sur toutes les pages
        code2 = code.replace("  right-margin = 2\\cm\n}", _FOOTER_PAPER, 1)
        if code2 != code:
            ly.write_text(code2, encoding="utf8")
            for f in output_pngs(outdir, basename) + [pdf]:
                f.unlink(missing_ok=True)
            proc = _run_lilypond(cmd)
            res.log += "\n[page blanche finale evitee : pied de page sur toutes les pages]\n" + proc.stderr
            pngs = output_pngs(outdir, basename)
    if not keep_midi:
        for f in _own_midis(outdir, basename):
            f.unlink()
    res.pdf = pdf if pdf.exists() else None
    res.pngs = pngs
    return res


_FOOTER_PAPER = ("  right-margin = 2\\cm\n"
                 "  bottom-margin = 12\\mm\n"
                 "  oddFooterMarkup = \\markup { \\fill-line { \\null \\fontsize #-1 \\fromproperty #'header:tagline \\null } }\n"
                 "  evenFooterMarkup = \\markup { \\fill-line { \\null \\fontsize #-1 \\fromproperty #'header:tagline \\null } }\n}")


def _last_page_is_blank(pdf: Path) -> bool:
    """Vrai si la derniere page du PDF ne contient que le pied de page (numero + credit), donc aucune musique. Faux en cas de doute."""
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(pdf))
        n = len(doc)
        if n < 2:
            return False
        text = doc[n - 1].get_textpage().get_text_range()
        import re
        text = re.sub(r"Tablature.*?Lilypond", " ", text, flags=re.S)       # credit du pied de page (ou \\tabliato : « Edite avec ... »)
        text = re.sub(r"[^\n]*Tabliato[^\n]*", " ", text)
        return len("".join(ch for ch in text if ch.isalpha())) == 0
    except Exception as exc:
        diag.swallowed("render._last_page_is_blank", exc)
        return False


# ---------------------------------------------------------------------------
def export_tabliato_keyboard(kb: Keyboard, outdir: Path, name: str) -> Dict[str, Path]:
    """Ecrit les CSV de clavier au format Tabliato pour pouvoir ouvrir le .dtb dans Tabliato.

    A copier dans le dossier `keyboards` de Tabliato ; ajouter la ligne de `assemblage.txt` a
    `assemblages_utilisateur.csv`.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    right = outdir / f"{name}_droite.csv"
    left = outdir / f"{name}_gauche.csv"
    rows = sorted(kb.buttons, key=lambda b: (b.sens != "t", b.rank, b.num))
    right.write_text("".join(f"{b.tab};{b.lily}\n" for b in rows), encoding="utf8")
    seen, lrows = set(), []
    for b in kb.lh:
        if b.label not in seen:
            seen.add(b.label)
            lrows.append(f"{b.label};{b.lily}\n")
    left.write_text("".join(lrows), encoding="utf8")
    asm = outdir / "assemblage.txt"
    asm.write_text(f"{name};{kb.name};{name}_droite;{name}_gauche\n", encoding="utf8")
    return {"droite": right, "gauche": left, "assemblage": asm}
