"""
ÉTAPE 3 — « APPRENTISSAGE » : VAD PAR DOUBLE SEUILLAGE ADAPTATIF
================================================================
Le VAD (Voice Activity Detection) décide, pour chaque trame, si c'est de la
PAROLE ou du SILENCE. On utilise l'algorithme classique à double seuil de
Rabiner & Sambur (1975), rendu ADAPTATIF :

1) Apprentissage du profil de bruit ambiant (propre à chaque appel / canal)
   On prend les 10 % de trames les moins énergétiques : elles représentent
   le bruit de fond (souffle de ligne, ventilation, bruit du plateau).
   On en « apprend » la moyenne et l'écart-type de l'énergie (dB) et du ZCR.

2) Calcul de trois seuils à partir de ce profil
     ITL  (seuil bas d'énergie)   = bruit + max(k_bas  * sigma, 6 dB)
     ITU  (seuil haut d'énergie)  = bruit + max(k_haut * sigma, 12 dB)
     IZCT (seuil de ZCR)          = ZCR_bruit + 2 * sigma_ZCR
   -> Les seuils s'adaptent automatiquement : un appel bruyant aura des seuils
      plus hauts qu'un appel enregistré dans un bureau calme.

3) Décision à double seuil (hystérésis)
   * une zone n'est validée comme parole que si l'énergie dépasse ITU
     (on est sûr que c'est de la voix) ;
   * ses frontières sont ensuite étendues tant que l'énergie reste > ITL ;
   * puis étendues encore (max 250 ms) tant que le ZCR > IZCT : on récupère
     les consonnes sourdes (« s », « f », « ch ») en début/fin de mot.

4) Lissage temporel
   * les micro-pauses < 300 ms (respiration entre deux mots) sont comblées ;
   * les détections < 150 ms (clics, bruits de clavier) sont supprimées.

5) Anti-diaphonie (spécifique aux appels stéréo)
   La voix du client « fuit » souvent faiblement dans le canal de l'agent
   (écho de ligne / casque). Un segment détecté sur un canal est rejeté si,
   en médiane, il est > 12 dB plus faible que l'autre canal au même moment :
   ce n'est que l'écho de l'autre interlocuteur.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class VADParams:
    noise_percentile: float = 10.0   # % de trames les plus faibles = bruit
    k_low: float = 3.0               # multiplicateur d'écart-type, seuil bas
    k_high: float = 6.0              # multiplicateur d'écart-type, seuil haut
    min_low_margin_db: float = 6.0   # marge minimale au-dessus du bruit (seuil bas)
    min_high_margin_db: float = 12.0 # marge minimale au-dessus du bruit (seuil haut)
    zcr_k: float = 2.0
    max_zcr_ext_s: float = 0.25      # extension max par le ZCR
    min_silence_s: float = 0.30      # pauses plus courtes -> comblées
    min_speech_s: float = 0.15       # paroles plus courtes -> supprimées
    crosstalk_margin_db: float = 12.0


@dataclass
class VADResult:
    mask: np.ndarray                 # booléen par trame : True = parole
    segments: list                   # [(début_s, fin_s), ...]
    thresholds: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------------
def runs(mask: np.ndarray):
    """Renvoie les intervalles [a, b) où mask est True (indices de trames)."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return list(zip(starts, ends))


def mask_to_segments(mask: np.ndarray, hop_s: float):
    return [(a * hop_s, b * hop_s) for a, b in runs(mask)]


def learn_noise_profile(ste_db: np.ndarray, zcr: np.ndarray, percentile: float = 10.0) -> dict:
    """« Apprentissage » du profil de bruit à partir des trames les plus faibles."""
    thr = np.percentile(ste_db, percentile)
    sel = ste_db <= thr
    return {
        "noise_db": float(np.mean(ste_db[sel])),
        "noise_std_db": float(np.std(ste_db[sel]) + 1e-6),
        "noise_zcr": float(np.mean(zcr[sel])),
        "noise_zcr_std": float(np.std(zcr[sel]) + 1e-6),
        "speech_peak_db": float(np.percentile(ste_db, 97)),
    }


def compute_thresholds(profile: dict, p: VADParams) -> dict:
    n, s = profile["noise_db"], profile["noise_std_db"]
    dyn = max(profile["speech_peak_db"] - n, 1.0)      # dynamique du canal
    itl = n + min(max(p.k_low * s, p.min_low_margin_db), 0.35 * dyn)
    itu = n + min(max(p.k_high * s, p.min_high_margin_db), 0.60 * dyn)
    itu = max(itu, itl + 3.0)
    izct = profile["noise_zcr"] + p.zcr_k * profile["noise_zcr_std"]
    izct = min(max(izct, 0.10), 0.45)
    return {"ITL_db": float(itl), "ITU_db": float(itu), "IZCT": float(izct), **profile}


def fill_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    r = runs(mask)
    for (a1, b1), (a2, b2) in zip(r[:-1], r[1:]):
        if a2 - b1 <= max_gap:
            out[b1:a2] = True
    return out


def remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    for a, b in runs(mask):
        if b - a < min_len:
            out[a:b] = False
    return out


# ----------------------------------------------------------------------------
# VAD principal
# ----------------------------------------------------------------------------
def double_threshold_vad(ste_db: np.ndarray, zcr: np.ndarray, hop_s: float,
                         p: VADParams = VADParams()) -> VADResult:
    profile = learn_noise_profile(ste_db, zcr, p.noise_percentile)
    th = compute_thresholds(profile, p)
    itl, itu, izct = th["ITL_db"], th["ITU_db"], th["IZCT"]
    n = len(ste_db)

    # (a) zones au-dessus du seuil bas, (b) gardées seulement si elles touchent le seuil haut
    mask = np.zeros(n, dtype=bool)
    for a, b in runs(ste_db > itl):
        if np.max(ste_db[a:b]) > itu:
            mask[a:b] = True

    # (c) extension des frontières grâce au ZCR (consonnes sourdes)
    max_ext = int(round(p.max_zcr_ext_s / hop_s))
    weak_floor = profile["noise_db"] + 3.0
    for a, b in runs(mask.copy()):
        i = a - 1
        while i >= 0 and a - i <= max_ext and zcr[i] > izct and ste_db[i] > weak_floor:
            mask[i] = True
            i -= 1
        j = b
        while j < n and j - b < max_ext and zcr[j] > izct and ste_db[j] > weak_floor:
            mask[j] = True
            j += 1

    # (d) lissage temporel
    mask = fill_short_gaps(mask, int(round(p.min_silence_s / hop_s)))
    mask = remove_short_runs(mask, int(round(p.min_speech_s / hop_s)))
    return VADResult(mask=mask, segments=mask_to_segments(mask, hop_s), thresholds=th)


def suppress_crosstalk(res_a: VADResult, db_a: np.ndarray,
                       res_b: VADResult, db_b: np.ndarray,
                       hop_s: float, margin_db: float = 12.0):
    """Supprime, sur chaque canal, les segments qui ne sont que l'écho de l'autre canal."""
    n = min(len(db_a), len(db_b))
    out = []
    for res, mine, other in ((res_a, db_a, db_b), (res_b, db_b, db_a)):
        mask = res.mask[:n].copy()
        removed = 0
        for a, b in runs(mask):
            if np.median(mine[a:b] - other[a:b]) < -margin_db:
                mask[a:b] = False
                removed += 1
        th = dict(res.thresholds, crosstalk_segments_removed=removed)
        out.append(VADResult(mask=mask, segments=mask_to_segments(mask, hop_s), thresholds=th))
    return out[0], out[1]
