"""
ÉTAPE 4 (cahier des charges) — RECONNAISSANCE DE LA DYNAMIQUE D'APPEL
=====================================================================
À partir des indicateurs et des statistiques, on :
  1. classe la dynamique de l'appel (équilibre de la parole, rythme, tension) ;
  2. produit une SYNTHÈSE TEXTUELLE en français (pourcentage de parole, durée des silences...).

Les seuils de classification sont des valeurs de départ, modifiables ici.
"""

BAL_AGENT_DOMINE = 65.0     # part de l'agent (% de la parole) au-dessus de laquelle il domine
BAL_CLIENT_DOMINE = 35.0    # en dessous : le client domine
SILENCE_ELEVE = 35.0        # % de silence : échange haché
SILENCE_FAIBLE = 15.0       # % de silence : échange dense


def classify_dynamics(k: dict, score: int) -> dict:
    part = k["part_agent_dans_conversation"]
    if part > BAL_AGENT_DOMINE:
        equilibre = "dominé par l'agent"
    elif part < BAL_CLIENT_DOMINE:
        equilibre = "dominé par le client"
    else:
        equilibre = "équilibré"

    sil = k["pct_silence"]
    rythme = "haché (beaucoup de silence)" if sil > SILENCE_ELEVE else ("dense" if sil < SILENCE_FAIBLE else "normal")

    signes = []
    if (k.get("interruptions_par_agent") or 0) + (k.get("interruptions_par_client") or 0) >= 3:
        signes.append("interruptions répétées")
    if (k.get("tendance_energie_client_db_par_min") or 0) > 3.0:
        signes.append("voix du client de plus en plus forte")
    if k["nb_dead_air"] >= 1:
        signes.append("blancs prolongés")
    tension = "tendue" if len(signes) >= 2 else ("à surveiller" if signes else "fluide")

    global_ = "fluide" if score >= 85 else ("à surveiller" if score >= 60 else "dégradée")
    return {"equilibre_parole": equilibre, "rythme": rythme, "tension": tension,
            "signes": signes, "qualite_globale": global_}


def _f(x, unit=""):
    return "n/a" if x is None else f"{str(x).replace('.', ',')}{unit}"


def textual_summary(k: dict, stats: dict, dyn: dict, score: int, mode: str) -> list:
    """Liste de phrases en français décrivant l'appel."""
    L = []
    L.append(f"Appel de {_f(k['duree_appel_s'], ' s')} analysé en mode {mode}.")
    L.append(f"Pourcentage de parole : agent {_f(k['pct_parole_agent'], ' %')} ({_f(k['temps_parole_agent_s'], ' s')}), "
             f"client {_f(k['pct_parole_client'], ' %')} ({_f(k['temps_parole_client_s'], ' s')}) ; "
             f"le silence représente {_f(k['pct_silence'], ' %')} de l'appel.")
    p = stats["pauses_silence_mutuel_s"]
    L.append(f"Silences : {p['n']} pauses, durée médiane {_f(p['mediane'], ' s')}, la plus longue {_f(k['plus_long_silence_s'], ' s')}. "
             + (f"{k['nb_dead_air']} blanc(s) de {_f(k['duree_dead_air_s'], ' s')} au total (silence mutuel ≥ 3 s)."
                if k["nb_dead_air"] else "Aucun blanc prolongé."))
    r = stats["temps_reponse_agent_s"]
    if r["n"]:
        L.append(f"L'agent met en moyenne {_f(r['moyenne'], ' s')} à répondre (médiane {_f(r['mediane'], ' s')}, pire cas {_f(r['max'], ' s')}).")
    if k.get("interruptions_par_agent") is not None:
        L.append(f"Interruptions : {k['interruptions_par_agent']} par l'agent, {k['interruptions_par_client']} par le client ; "
                 f"{k['nb_tours_de_parole']} tours de parole.")
    else:
        L.append(f"{k['nb_tours_de_parole']} tours de parole ; interruptions non mesurables en mono.")
    tr = k.get("tendance_energie_client_db_par_min")
    if tr is not None:
        L.append(f"Énergie de la voix du client : {'en hausse' if tr > 0.5 else ('en baisse' if tr < -0.5 else 'stable')} "
                 f"({_f(tr, ' dB/min')}).")
    L.append(f"Dynamique : échange {dyn['equilibre_parole']}, rythme {dyn['rythme']}, tension {dyn['tension']}"
             + (f" ({', '.join(dyn['signes'])})" if dyn["signes"] else "") + ".")
    L.append(f"Qualité globale {dyn['qualite_globale']} : score {score}/100.")
    return L
