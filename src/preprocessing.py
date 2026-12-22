"""
ÉTAPE 1 — PRÉTRAITEMENT
=======================
Objectif : préparer le signal pour que chaque interlocuteur soit traité séparément.

  1. Chargement du fichier audio (wav, mp3, ogg, flac...)
  2. Démultiplexage des canaux : un appel de centre d'appels est souvent
     enregistré en STÉRÉO -> canal gauche = Agent, canal droit = Client.
     Si le fichier est MONO, on garde un seul canal et la séparation
     Agent/Client sera faite plus tard par une diarisation légère.
  3. Rééchantillonnage à une fréquence fixe (16 kHz = standard téléphonie/voix).
  4. Suppression de la composante continue (DC offset) + normalisation du gain.
  5. Découpage en trames courtes (20 ms, pas de 10 ms) : sur une durée aussi
     courte, la voix est considérée comme un signal stationnaire.
"""
from dataclasses import dataclass, field

import numpy as np
import librosa

TARGET_SR = 16_000  # fréquence d'échantillonnage cible (Hz)


@dataclass
class CallAudio:
    """Conteneur des signaux prétraités d'un appel."""
    sr: int
    channels: dict          # {"agent": np.ndarray, "client": np.ndarray} ou {"mixte": np.ndarray}
    is_stereo: bool
    duration: float         # secondes
    source: str = ""
    meta: dict = field(default_factory=dict)


def load_audio(path: str, sr: int = TARGET_SR):
    """Charge le fichier SANS le convertir en mono, pour garder les canaux séparés.
    Renvoie un tableau (n_canaux, n_échantillons) rééchantillonné à `sr`."""
    y, file_sr = librosa.load(path, sr=sr, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]
    return y.astype(np.float32), sr


def remove_dc(x: np.ndarray) -> np.ndarray:
    """Retire la composante continue (décalage du micro / de la ligne)."""
    return x - np.mean(x)


def normalize_gain(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Normalisation du gain en crête : le niveau le plus fort devient `peak`.
    Permet de comparer des appels enregistrés à des volumes différents."""
    m = np.max(np.abs(x))
    return x if m < 1e-9 else x * (peak / m)


def split_channels(y: np.ndarray, agent_channel: int = 0) -> dict:
    """Démultiplexage stéréo -> {agent, client}. Mono -> {mixte}."""
    if y.shape[0] >= 2:
        client_channel = 1 - agent_channel
        return {"agent": y[agent_channel], "client": y[client_channel]}
    return {"mixte": y[0]}


def preprocess(path: str, sr: int = TARGET_SR, agent_channel: int = 0) -> CallAudio:
    """Pipeline complet de prétraitement d'un appel."""
    y, sr = load_audio(path, sr)
    # Cas particulier : fichier stéréo dont les deux canaux sont identiques
    # (= mono dupliqué). On le traite alors comme un fichier mono.
    if y.shape[0] >= 2 and np.allclose(y[0], y[1], atol=1e-4):
        y = y[:1]
    chans = split_channels(y, agent_channel)
    # Note : on normalise avec un gain COMMUN aux deux canaux pour ne pas
    # amplifier artificiellement la diaphonie (écho de l'autre voix) d'un canal.
    common_peak = max(np.max(np.abs(remove_dc(c))) for c in chans.values())
    gain = 0.95 / common_peak if common_peak > 1e-9 else 1.0
    chans = {k: remove_dc(v) * gain for k, v in chans.items()}
    n = len(next(iter(chans.values())))
    return CallAudio(sr=sr, channels=chans, is_stereo=len(chans) == 2,
                     duration=n / sr, source=str(path))


def frame_signal(x: np.ndarray, sr: int, frame_ms: float = 20.0, hop_ms: float = 10.0) -> np.ndarray:
    """Découpe le signal en trames de `frame_ms` avec un pas de `hop_ms`.
    Renvoie une matrice (n_trames, taille_trame)."""
    frame_len = int(sr * frame_ms / 1000)
    hop_len = int(sr * hop_ms / 1000)
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n_frames = 1 + (len(x) - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    return x[idx]
