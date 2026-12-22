"""
Évaluation du VAD par rapport à une vérité terrain (appels simulés).

Métriques par trame de 10 ms :
  * Accuracy  = trames bien classées / total
  * Précision = parmi les trames détectées « parole », % vraiment de la parole
  * Rappel    = parmi les vraies trames de parole, % détectées
  * F1        = moyenne harmonique précision / rappel

Usage :
    python evaluate.py data/appel_tendu_stereo.wav data/appel_tendu_verite_terrain.npz
"""
import sys

import numpy as np

from src.pipeline import analyze_call


def frame_metrics(pred, truth):
    n = min(len(pred), len(truth))
    p, t = pred[:n].astype(bool), truth[:n].astype(bool)
    tp = np.sum(p & t); fp = np.sum(p & ~t); fn = np.sum(~p & t); tn = np.sum(~p & ~t)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / n, "precision": prec, "rappel": rec, "f1": f1}


def evaluate(audio_path, truth_path):
    res = analyze_call(audio_path)
    gt = np.load(truth_path)
    out = {}
    for who in ("agent", "client"):
        out[who] = frame_metrics(res.masks[who], gt[who])
        out[who]["parole_predite_s"] = round(res.masks[who].sum() * 0.01, 1)
        out[who]["parole_reelle_s"] = round(gt[who].sum() * 0.01, 1)
    return out, res


if __name__ == "__main__":
    audio, truth = sys.argv[1], sys.argv[2]
    m, res = evaluate(audio, truth)
    print(f"Évaluation VAD — {audio}  (mode {res.mode})")
    for who, d in m.items():
        print(f"  {who:<7} acc={d['accuracy']:.3f}  préc={d['precision']:.3f}  "
              f"rappel={d['rappel']:.3f}  F1={d['f1']:.3f}   "
              f"parole prédite {d['parole_predite_s']} s / réelle {d['parole_reelle_s']} s")
