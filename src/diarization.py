"""
CAS MONO — DIARISATION LÉGÈRE (« qui parle quand ? »)
====================================================
Quand l'appel est enregistré en MONO, on ne peut pas séparer Agent et Client
par canal. On utilise alors une diarisation simple, 100 % CPU :

  1. Le VAD (étape 2) donne les segments de parole du signal mixte.
  2. Chaque segment est découpé en morceaux de ~1,5 s.
  3. Chaque morceau est résumé par un vecteur MFCC (moyenne + écart-type de
     13 coefficients cepstraux) : c'est une « empreinte » du timbre de voix.
  4. Un K-Means à 2 classes regroupe les morceaux en 2 locuteurs.
  5. Heuristique métier : l'AGENT est celui qui parle en premier
     (il décroche et dit « Bonjour, service client... »).

Limite : en mono on ne détecte pas les chevauchements de parole.
"""
import numpy as np
import librosa
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .vad import runs


def _chunks(a: int, b: int, size: int):
    """Découpe l'intervalle de trames [a, b) en morceaux de taille ~size."""
    if b - a <= size * 1.5:
        return [(a, b)]
    n = int(round((b - a) / size))
    edges = np.linspace(a, b, n + 1).astype(int)
    return list(zip(edges[:-1], edges[1:]))


def diarize_two_speakers(x: np.ndarray, sr: int, speech_mask: np.ndarray, hop_s: float,
                         chunk_s: float = 1.5, seed: int = 0):
    """Renvoie (masque_agent, masque_client, infos)."""
    hop = int(sr * hop_s)
    pieces, feats = [], []
    for a, b in runs(speech_mask):
        for c, d in _chunks(a, b, int(chunk_s / hop_s)):
            seg = x[c * hop: d * hop]
            if len(seg) < int(0.2 * sr):
                continue
            mf = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13, n_fft=512, hop_length=160)
            feats.append(np.concatenate([mf.mean(axis=1), mf.std(axis=1)]))
            pieces.append((c, d))

    agent = np.zeros_like(speech_mask)
    client = np.zeros_like(speech_mask)
    if len(pieces) < 2:
        agent[:] = speech_mask
        return agent, client, {"n_chunks": len(pieces)}

    X = StandardScaler().fit_transform(np.array(feats))
    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(X)
    agent_label = labels[0]  # le premier à parler = l'agent
    for (c, d), lab in zip(pieces, labels):
        (agent if lab == agent_label else client)[c:d] = True
    return agent, client, {"n_chunks": len(pieces)}
