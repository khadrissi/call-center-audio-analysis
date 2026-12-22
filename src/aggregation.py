"""
ÉTAPE 3 (cahier des charges) — MODÉLISATION ET AGRÉGATION STATISTIQUE
=====================================================================
Les décisions parole / silence de chaque canal (étape VAD) sont agrégées en un
petit « modèle statistique » de l'appel :

  * distribution des durées d'intervention de chaque interlocuteur,
  * distribution des durées de silence mutuel (pauses),
  * distribution des temps de réponse (agent après client, client après agent),
  * évolution temporelle des parts de parole par fenêtre (5 s par défaut),
    avec sa tendance (points de pourcentage par minute).

Ce sont des indicateurs métiers *temporels* : ils décrivent comment l'échange
évolue, et pas seulement son total.
"""
import numpy as np

from .vad import runs
from .analytics import response_times


def describe(values) -> dict:
    """Résumé statistique d'une liste de durées (en secondes)."""
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return {"n": 0, "moyenne": None, "mediane": None, "ecart_type": None, "p90": None, "min": None, "max": None, "total": 0.0}
    r = lambda x: round(float(x), 2)
    return {"n": int(v.size), "moyenne": r(v.mean()), "mediane": r(np.median(v)), "ecart_type": r(v.std()),
            "p90": r(np.percentile(v, 90)), "min": r(v.min()), "max": r(v.max()), "total": r(v.sum())}


def windowed_shares(agent, client, hop_s, window_s=5.0):
    """Part de parole de chaque interlocuteur et de silence par fenêtre de `window_s` secondes."""
    per = max(1, int(round(window_s / hop_s)))
    n = min(len(agent), len(client))
    t, pa, pc, ps = [], [], [], []
    for i in range(int(np.ceil(n / per))):
        sl = slice(i * per, min((i + 1) * per, n))
        a, c = agent[sl], client[sl]
        L = max(1, len(a))
        t.append((i + 0.5) * window_s)
        pa.append(100.0 * a.sum() / L)
        pc.append(100.0 * c.sum() / L)
        ps.append(100.0 * (~a & ~c).sum() / L)
    return np.array(t), np.array(pa), np.array(pc), np.array(ps)


def _slope_per_min(t, y):
    if len(t) < 3:
        return 0.0
    return float(np.polyfit(t / 60.0, y, 1)[0])


def aggregate_call(agent, client, hop_s, window_s=5.0) -> dict:
    n = min(len(agent), len(client))
    agent, client = agent[:n].astype(bool), client[:n].astype(bool)
    silence = ~agent & ~client
    seg = lambda m: [(b - a) * hop_s for a, b in runs(m)]
    t, pa, pc, ps = windowed_shares(agent, client, hop_s, window_s)
    return {
        "interventions_agent_s": describe(seg(agent)),
        "interventions_client_s": describe(seg(client)),
        "pauses_silence_mutuel_s": describe(seg(silence)),
        "temps_reponse_agent_s": describe(response_times(client, agent, hop_s)),
        "temps_reponse_client_s": describe(response_times(agent, client, hop_s)),
        "evolution": {
            "fenetre_s": window_s,
            "temps_s": [round(float(x), 1) for x in t],
            "pct_parole_agent": [round(float(x), 1) for x in pa],
            "pct_parole_client": [round(float(x), 1) for x in pc],
            "pct_silence": [round(float(x), 1) for x in ps],
        },
        "tendance_pct_par_min": {
            "parole_agent": round(_slope_per_min(t, pa), 2),
            "parole_client": round(_slope_per_min(t, pc), 2),
            "silence": round(_slope_per_min(t, ps), 2),
        },
    }
