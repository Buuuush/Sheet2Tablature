"""Option « audio » : extraire la melodie d'un enregistrement (mp3, wav, flac...) et la convertir en partition MusicXML,
que le reste du programme transforme en tablature (boutons, soufflet, basses, PDF, TEF...).

Chaine : decodage -> notes (Basic Pitch ONNX, ou pYIN en repli) -> choix de la melodie parmi les notes simultanees
-> battue / mesure / quantification -> MusicXML + MIDI + piano-roll (+ controle d'ecoute).

Voir README.md (option audio) et RESTE_A_FAIRE.md pour les limites. Les dependances (librosa, onnxruntime, basic-pitch...) sont facultatives :
ils s'installent a part (`accordeon-tab --installer-audio`, dans un environnement virtuel, apres accord) et jamais pendant une conversion.
"""
from .io import AUDIO_EXT, AudioError
from .pipeline import AudioInfo, AudioOptions, to_musicxml

__all__ = ["AUDIO_EXT", "AudioError", "AudioInfo", "AudioOptions", "to_musicxml"]
