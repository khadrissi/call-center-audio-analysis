"""
Démo interactive — Call Center Audio Analysis
Lancer :  streamlit run app.py
"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline import PipelineConfig, analyze_call, to_report
from src import visualize as viz

st.set_page_config(page_title="Analyse audio centre d'appels", page_icon="🎧", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = {
    "Appel calme (stéréo)": "data/appel_calme_stereo.wav",
    "Appel tendu (stéréo)": "data/appel_tendu_stereo.wav",
    "Appel tendu (mono -> diarisation)": "data/appel_tendu_mono.wav",
}

# --------------------------------------------------------------------------- barre latérale
st.sidebar.title("🎧 Paramètres")
source = st.sidebar.radio("Source audio", ["Appel de démonstration", "Importer un fichier"])
path = None
if source == "Appel de démonstration":
    choice = st.sidebar.selectbox("Appel", list(DEMOS))
    path = os.path.join(HERE, DEMOS[choice])
else:
    up = st.sidebar.file_uploader("Fichier audio (wav, mp3, ogg, flac)", type=["wav", "mp3", "ogg", "flac"])
    if up is not None:
        suffix = os.path.splitext(up.name)[1]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(up.getbuffer())
        tmp.close()
        path = tmp.name

st.sidebar.markdown("**Prétraitement**")
agent_right = st.sidebar.checkbox("L'agent est sur le canal DROIT", value=False)
frame_ms = st.sidebar.select_slider("Taille de trame (ms)", [10, 20, 25, 30], value=20)
st.sidebar.markdown("**VAD (double seuil adaptatif)**")
low_margin = st.sidebar.slider("Marge seuil bas ITL (dB)", 3.0, 15.0, 6.0, 0.5)
high_margin = st.sidebar.slider("Marge seuil haut ITU (dB)", 6.0, 25.0, 12.0, 0.5)
min_sil = st.sidebar.slider("Pause comblée si < (ms)", 100, 800, 300, 50)
st.sidebar.markdown("**Indicateurs**")
dead_air = st.sidebar.slider("Seuil « dead air » (s)", 1.0, 10.0, 3.0, 0.5)

# --------------------------------------------------------------------------- en-tête
st.title("Analyse audio d'appels de centre d'appels")
st.caption("Pipeline CPU en 4 étapes : Prétraitement → Caractéristiques (STE, ZCR, VAD, énergie) → "
           "Agrégation statistique → Dynamique d'appel et indicateurs textuels")

if path is None:
    st.info("Choisissez un appel de démonstration ou importez un fichier dans la barre latérale.")
    st.stop()

st.audio(path)

cfg = PipelineConfig(frame_ms=float(frame_ms), agent_channel=1 if agent_right else 0)
cfg.vad.min_low_margin_db = low_margin
cfg.vad.min_high_margin_db = high_margin
cfg.vad.min_silence_s = min_sil / 1000.0
cfg.kpi.dead_air_s = dead_air


@st.cache_data(show_spinner="Analyse en cours…")
def run(path, cfg_key):
    return analyze_call(path, cfg)


res = run(path, (frame_ms, agent_right, low_margin, high_margin, min_sil, dead_air))
k = res.kpis

# --------------------------------------------------------------------------- KPIs
st.subheader(f"Résultats — mode {res.mode}")
c = st.columns(5)
c[0].metric("Durée", f"{k['duree_appel_s']:.0f} s")
c[1].metric("Parole agent", f"{k['pct_parole_agent']} %")
c[2].metric("Parole client", f"{k['pct_parole_client']} %")
c[3].metric("Silence", f"{k['pct_silence']} %")
c[4].metric("Score qualité", f"{res.score}/100")
c = st.columns(5)
c[0].metric("Dead air", f"{k['nb_dead_air']} ({k['duree_dead_air_s']} s)")
c[1].metric("Plus long silence", f"{k['plus_long_silence_s']} s")
c[2].metric("Tours de parole", k["nb_tours_de_parole"])
c[3].metric("Interruptions agent", "n/a" if k["interruptions_par_agent"] is None else k["interruptions_par_agent"])
c[4].metric("Réponse moy. agent", "n/a" if k["temps_reponse_moyen_agent_s"] is None else f"{k['temps_reponse_moyen_agent_s']} s")

if res.alerts:
    for a in res.alerts:
        st.warning(f"−{a['penalite']} · {a['message']}")
else:
    st.success("Aucune alerte : appel fluide.")

# Synthèse textuelle + dynamique (étape 4 du cahier des charges)
d = res.dynamics
st.subheader("Synthèse de l'appel")
c = st.columns(4)
c[0].metric("Équilibre de la parole", d["equilibre_parole"])
c[1].metric("Rythme", d["rythme"])
c[2].metric("Tension", d["tension"])
c[3].metric("Qualité globale", d["qualite_globale"])
st.info("\n".join(f"- {line}" for line in res.summary))

tabs = st.tabs(["Chronologie", "Énergie", "VAD expliqué", "Signal", "Statistiques", "Détails"])
with tabs[0]:
    st.pyplot(viz.plot_timeline(res))
    st.pyplot(viz.plot_distribution(res))
with tabs[1]:
    st.pyplot(viz.plot_energy(res))
    st.caption("Une pente positive de l'énergie du client peut signaler une montée de tension "
               "(indice acoustique seulement, ce n'est pas une détection d'émotion).")
with tabs[2]:
    who = st.radio("Canal", ["agent", "client"], horizontal=True) if res.audio.is_stereo else "mixte"
    st.pyplot(viz.plot_vad_features(res, who))
    th = res.vad[who].thresholds
    st.json({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in th.items()})
with tabs[3]:
    st.pyplot(viz.plot_waveforms(res))
with tabs[4]:
    st.caption("Agrégation statistique des indicateurs temporels (étape 3 du cahier des charges).")
    st.pyplot(viz.plot_evolution(res))
    names = {"interventions_agent_s": "Interventions de l'agent (s)", "interventions_client_s": "Interventions du client (s)",
             "pauses_silence_mutuel_s": "Pauses / silences mutuels (s)", "temps_reponse_agent_s": "Temps de réponse de l'agent (s)",
             "temps_reponse_client_s": "Temps de réponse du client (s)"}
    rows = [{"Mesure": names[key], **{kk: ("n/a" if v is None else v) for kk, v in res.stats[key].items()}} for key in names]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    tr = res.stats["tendance_pct_par_min"]
    st.write(f"Tendance par minute — parole agent : {tr['parole_agent']:+} pts · parole client : {tr['parole_client']:+} pts · silence : {tr['silence']:+} pts")
with tabs[5]:
    df = pd.DataFrame([{"Indicateur": kk, "Valeur": str(v)} for kk, v in k.items()])
    st.dataframe(df, hide_index=True, width="stretch")
    rep = to_report(res)
    st.download_button("Télécharger le rapport JSON", json.dumps(rep, ensure_ascii=False, indent=2),
                       file_name="rapport_appel.json", mime="application/json")
