"""
ÉTAPE 4 — RECONNAISSANCE DE LA DYNAMIQUE D'APPEL & INDICATEURS MÉTIERS
=====================================================================
À partir des masques de parole Agent / Client (une valeur par trame de 10 ms),
on agrège des indicateurs temporels utilisés en centre d'appels :

  * temps de parole de chaque interlocuteur et % de parole
  * ratio « Talk-to-Listen » de l'agent (agent parle / client parle)
  * silences mutuels, « dead air » (silence >= 3 s, ex. mise en attente)
  * chevauchements (les deux parlent en même temps) et interruptions
  * nombre de tours de parole, longueur moyenne des interventions
  * temps de réponse moyen de l'agent après que le client a fini de parler
  * énergie moyenne de chaque voix et sa tendance au cours de l'appel

Puis on applique des règles métier simples et transparentes pour produire
des alertes et un score de qualité indicatif sur 100.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .vad import runs, mask_to_segments


@dataclass
class KPIParams:
    dead_air_s: float = 3.0            # silence mutuel considéré comme « blanc » (dead air)
    min_interrupt_overlap_s: float = 0.3
    energy_window_s: float = 5.0


def _seconds(mask, hop_s):
    return float(np.sum(mask) * hop_s)


def _pct(part, total):
    return round(100.0 * part / total, 1) if total > 0 else 0.0


def count_turns(agent, client):
    """Nombre de tours de parole : séquence des locuteurs (hors silence et chevauchement)."""
    seq = np.where(agent & ~client, 1, np.where(client & ~agent, 2, 0))
    seq = seq[seq > 0]
    if len(seq) == 0:
        return 0
    return int(1 + np.sum(seq[1:] != seq[:-1]))


def count_interruptions(interrupter, speaker, hop_s, min_overlap_s):
    """Interruption : `interrupter` commence à parler alors que `speaker` parle déjà,
    et les deux voix se chevauchent pendant au moins `min_overlap_s`."""
    n, min_len = 0, int(round(min_overlap_s / hop_s))
    for a, b in runs(interrupter):
        if a > 0 and speaker[a] and speaker[a - 1]:
            if np.sum(speaker[a:b]) >= min_len:
                n += 1
    return n


def response_times(first, second, hop_s, max_wait_s=10.0):
    """Délais entre la fin d'une intervention de `first` et le début de la
    réponse de `second` (on ignore les attentes > max_wait_s, ex. mise en attente)."""
    s_starts = [a for a, _ in runs(second)]
    out = []
    for _, b in runs(first):
        nxt = [a for a in s_starts if a >= b]
        if nxt:
            gap = (nxt[0] - b) * hop_s
            if 0 <= gap <= max_wait_s:
                out.append(gap)
    return out


def energy_trend(times, energy_db):
    """Pente de l'énergie (dB par minute) via une régression linéaire simple."""
    ok = ~np.isnan(energy_db)
    if ok.sum() < 3:
        return 0.0
    slope = np.polyfit(times[ok] / 60.0, energy_db[ok], 1)[0]
    return float(slope)


def compute_kpis(agent, client, hop_s, duration_s, energy=None, p: KPIParams = KPIParams(),
                 stereo=True):
    """`energy` = {"agent": (t, dB), "client": (t, dB)} issu de features.energy_over_time."""
    n = min(len(agent), len(client))
    agent, client = agent[:n].astype(bool), client[:n].astype(bool)
    total = n * hop_s

    overlap = agent & client
    silence = ~agent & ~client
    dead_air = np.zeros(n, dtype=bool)
    min_dead = int(round(p.dead_air_s / hop_s))
    for a, b in runs(silence):
        if b - a >= min_dead:
            dead_air[a:b] = True
    sil_runs = [(b - a) * hop_s for a, b in runs(silence)]

    t_agent, t_client = _seconds(agent, hop_s), _seconds(client, hop_s)
    seg_a = [(b - a) * hop_s for a, b in runs(agent)]
    seg_c = [(b - a) * hop_s for a, b in runs(client)]
    rt = response_times(client, agent, hop_s)

    k = {
        "duree_appel_s": round(total, 1),
        "temps_parole_agent_s": round(t_agent, 1),
        "temps_parole_client_s": round(t_client, 1),
        "pct_parole_agent": _pct(t_agent, total),
        "pct_parole_client": _pct(t_client, total),
        "part_agent_dans_conversation": _pct(t_agent, t_agent + t_client),
        "ratio_talk_to_listen_agent": round(t_agent / t_client, 2) if t_client > 0 else None,
        "silence_mutuel_s": round(_seconds(silence, hop_s), 1),
        "pct_silence": _pct(_seconds(silence, hop_s), total),
        "chevauchement_s": round(_seconds(overlap, hop_s), 1) if stereo else None,
        "pct_chevauchement": _pct(_seconds(overlap, hop_s), total) if stereo else None,
        "nb_dead_air": len(runs(dead_air)),
        "duree_dead_air_s": round(_seconds(dead_air, hop_s), 1),
        "plus_long_silence_s": round(max(sil_runs), 1) if sil_runs else 0.0,
        "nb_tours_de_parole": count_turns(agent, client),
        "nb_interventions_agent": len(seg_a),
        "nb_interventions_client": len(seg_c),
        "duree_moy_intervention_agent_s": round(float(np.mean(seg_a)), 1) if seg_a else 0.0,
        "duree_moy_intervention_client_s": round(float(np.mean(seg_c)), 1) if seg_c else 0.0,
        "plus_long_monologue_agent_s": round(max(seg_a), 1) if seg_a else 0.0,
        "interruptions_par_agent": count_interruptions(agent, client, hop_s, p.min_interrupt_overlap_s) if stereo else None,
        "interruptions_par_client": count_interruptions(client, agent, hop_s, p.min_interrupt_overlap_s) if stereo else None,
        "temps_reponse_moyen_agent_s": round(float(np.mean(rt)), 2) if rt else None,
    }
    if energy:
        for who in ("agent", "client"):
            t, e = energy[who]
            k[f"energie_moy_{who}_db"] = round(float(np.nanmean(e)), 1) if np.any(~np.isnan(e)) else None
            k[f"tendance_energie_{who}_db_par_min"] = round(energy_trend(t, e), 2)

    timeline = {
        "agent_seul": mask_to_segments(agent & ~client, hop_s),
        "client_seul": mask_to_segments(client & ~agent, hop_s),
        "chevauchement": mask_to_segments(overlap, hop_s),
        "dead_air": mask_to_segments(dead_air, hop_s),
    }
    return k, timeline


# ----------------------------------------------------------------------------
# Règles métier -> alertes + score indicatif
# ----------------------------------------------------------------------------
RULES = [
    # (condition, pénalité, message)
    (lambda k: k["nb_dead_air"] >= 1, lambda k: min(5 * k["nb_dead_air"], 20),
     "Blancs (dead air) >= 3 s détectés : client laissé sans réponse ou mis en attente."),
    (lambda k: k["part_agent_dans_conversation"] > 70, lambda k: 15,
     "L'agent monopolise la parole (> 70 %) : écoute active insuffisante."),
    (lambda k: k["part_agent_dans_conversation"] < 30, lambda k: 10,
     "L'agent parle très peu (< 30 %) : client possiblement non guidé."),
    (lambda k: (k["interruptions_par_agent"] or 0) >= 3, lambda k: 15,
     "L'agent interrompt souvent le client (>= 3 fois)."),
    (lambda k: k["pct_silence"] > 35, lambda k: 10,
     "Plus de 35 % de l'appel est du silence."),
    (lambda k: (k["temps_reponse_moyen_agent_s"] or 0) > 2.0, lambda k: 10,
     "Temps de réponse moyen de l'agent > 2 s."),
    (lambda k: (k.get("tendance_energie_client_db_par_min") or 0) > 3.0, lambda k: 10,
     "L'énergie de la voix du client augmente nettement : possible tension / insatisfaction."),
    (lambda k: k["plus_long_monologue_agent_s"] > 45, lambda k: 5,
     "Monologue de l'agent > 45 s."),
]


def evaluate_rules(k: dict):
    alerts, score = [], 100
    for cond, pen, msg in RULES:
        try:
            if cond(k):
                p = pen(k)
                score -= p
                alerts.append({"message": msg, "penalite": p})
        except (TypeError, KeyError):
            continue
    return max(score, 0), alerts
