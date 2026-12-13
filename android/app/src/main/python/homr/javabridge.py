"""Echange de tenseurs avec le code Java (LiteRT / ONNX Runtime) par fichiers temporaires.

Evite de convertir de gros tableaux numpy en tableaux Java element par element : Python ecrit le tenseur float32 dans un
fichier, le Java le lit (tampon direct) et ecrit le resultat (int64) dans un autre fichier que Python relit.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np


def run_via_files(java_call, array: np.ndarray) -> np.ndarray:
    """java_call(chemin_entree, chemin_sortie) ; retourne le contenu de la sortie en int64 (tableau plat)."""
    fd_in, path_in = tempfile.mkstemp(suffix=".f32")
    fd_out, path_out = tempfile.mkstemp(suffix=".i64")
    os.close(fd_in)
    os.close(fd_out)
    try:
        np.ascontiguousarray(array, dtype=np.float32).tofile(path_in)
        java_call(path_in, path_out)
        return np.fromfile(path_out, dtype=np.int64)
    finally:
        for p in (path_in, path_out):
            try:
                os.remove(p)
            except OSError:
                pass
