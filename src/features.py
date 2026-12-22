"""
ÉTAPE 2 — EXTRACTION DE CARACTÉRISTIQUES
========================================
Pour chaque trame de 20 ms on calcule deux grandeurs physiques simples :

* STE — Short-Time Energy (énergie à court terme)
      E[n] = (1/N) * somme_k ( x[k] * w[k] )^2
  La parole (surtout les voyelles) a beaucoup plus d'énergie que le silence.
  On l'exprime en décibels : E_dB = 10 * log10(E + eps).

* ZCR — Zero-Crossing Rate (taux de passage par zéro)
      Z[n] = (1/(2N)) * somme_k | sign(x[k]) - sign(x[k-1]) |
  Nombre de fois où le signal change de signe. Les consonnes sourdes
  (s, f, ch) ont peu d'énergie mais un ZCR élevé : le ZCR permet de ne pas
  les couper au début/à la fin des mots.

On calcule aussi l'évolution de l'énergie moyenne par fenêtres longues
(ex. 5 s) pour suivre la DYNAMIQUE de l'appel (montée du ton, calme...).
"""
import numpy as np

from .preprocessing import frame_signal

EPS = 1e-10


def short_time_energy(frames: np.ndarray) -> np.ndarray:
    """STE par trame, avec fenêtre de Hamming pour limiter les effets de bord."""
    w = np.hamming(frames.shape[1])
    return np.mean((frames * w) ** 2, axis=1)


def zero_crossing_rate(frames: np.ndarray) -> np.ndarray:
    """ZCR par trame (proportion d'échantillons où le signe change, entre 0 et 1)."""
    signs = np.sign(frames)
    signs[signs == 0] = 1
    return np.mean(np.abs(np.diff(signs, axis=1)) / 2.0, axis=1)


def to_db(energy: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(energy + EPS)


def extract_frame_features(x: np.ndarray, sr: int, frame_ms: float = 20.0, hop_ms: float = 10.0) -> dict:
    """Renvoie un dictionnaire de caractéristiques par trame pour UN canal."""
    frames = frame_signal(x, sr, frame_ms, hop_ms)
    ste = short_time_energy(frames)
    zcr = zero_crossing_rate(frames)
    times = np.arange(len(ste)) * hop_ms / 1000.0 + frame_ms / 2000.0  # centre de trame
    return {"ste": ste, "ste_db": to_db(ste), "zcr": zcr, "times": times,
            "hop_s": hop_ms / 1000.0, "frame_s": frame_ms / 1000.0}


def energy_over_time(ste: np.ndarray, speech_mask: np.ndarray, hop_s: float, window_s: float = 5.0):
    """Énergie moyenne (dB) de la PAROLE par fenêtre de `window_s` secondes.
    On ne moyenne que les trames où la personne parle : sinon les silences
    feraient baisser artificiellement la courbe.
    Renvoie (temps_centre_fenêtre, énergie_dB) ; NaN si pas de parole dans la fenêtre."""
    per_win = max(1, int(round(window_s / hop_s)))
    n_win = int(np.ceil(len(ste) / per_win))
    t, e = [], []
    for i in range(n_win):
        sl = slice(i * per_win, (i + 1) * per_win)
        m = speech_mask[sl]
        t.append((i + 0.5) * window_s)
        e.append(to_db(np.mean(ste[sl][m])) if m.sum() > 0 else np.nan)
    return np.array(t), np.array(e)
