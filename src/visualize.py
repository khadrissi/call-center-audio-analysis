"""Visualisations (matplotlib) — utilisées par le script CLI, l'app Streamlit et le rapport."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_AGENT = "#2563EB"     # bleu
C_CLIENT = "#EA580C"    # orange
C_OVER = "#B91C1C"      # rouge
C_DEAD = "#6B7280"      # gris
C_TXT = "#1F2937"

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 9,
    "axes.edgecolor": "#9CA3AF", "axes.labelcolor": C_TXT, "xtick.color": C_TXT, "ytick.color": C_TXT,
})

LABELS = {"agent": "Agent", "client": "Client", "mixte": "Signal mixte (mono)"}
COLORS = {"agent": C_AGENT, "client": C_CLIENT, "mixte": "#374151"}


def _shade(ax, segments, color, alpha=0.18):
    for a, b in segments:
        ax.axvspan(a, b, color=color, alpha=alpha, lw=0)


def plot_waveforms(res, max_points=60_000):
    """Forme d'onde de chaque canal + zones de parole détectées par le VAD."""
    chans = res.audio.channels
    fig, axes = plt.subplots(len(chans), 1, figsize=(11, 1.9 * len(chans) + 0.4), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (name, x) in zip(axes, chans.items()):
        step = max(1, len(x) // max_points)
        t = np.arange(0, len(x), step) / res.audio.sr
        ax.plot(t, x[::step], color=COLORS[name], lw=0.5)
        who = name if name in res.masks else None
        segs = res.vad[name].segments if name in res.vad else []
        _shade(ax, segs, COLORS[name])
        ax.set_ylabel(LABELS[name])
        ax.set_ylim(-1, 1)
    axes[0].set_title("Signal audio par canal — zones de parole détectées (VAD) en surbrillance")
    axes[-1].set_xlabel("Temps (s)")
    fig.tight_layout()
    return fig


def plot_vad_features(res, who="agent", t_max=None):
    """Explique le VAD : STE (dB) avec seuils ITL/ITU, ZCR avec seuil IZCT, décision finale."""
    key = who if who in res.features else "mixte"
    f, v = res.features[key], res.vad[key]
    th = v.thresholds
    t = f["times"]
    sel = slice(None) if t_max is None else t <= t_max
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(11, 5.6), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1.4, 0.6]})
    a1.plot(t[sel], f["ste_db"][sel], color=COLORS[key], lw=0.8)
    a1.axhline(th["noise_db"], color=C_DEAD, ls=":", lw=1, label=f"Bruit appris ({th['noise_db']:.0f} dB)")
    a1.axhline(th["ITL_db"], color="#16A34A", ls="--", lw=1.2, label=f"ITL seuil bas ({th['ITL_db']:.0f} dB)")
    a1.axhline(th["ITU_db"], color=C_OVER, ls="--", lw=1.2, label=f"ITU seuil haut ({th['ITU_db']:.0f} dB)")
    a1.set_ylabel("Énergie STE (dB)")
    a1.set_ylim(top=np.max(f["ste_db"][sel]) + 9)
    a1.legend(loc="upper right", fontsize=7.5, frameon=False, ncol=3)
    a1.set_title(f"Étape 2 — VAD à double seuil adaptatif ({LABELS[key]})")
    a2.plot(t[sel], f["zcr"][sel], color="#7C3AED", lw=0.7)
    a2.axhline(th["IZCT"], color="#7C3AED", ls="--", lw=1.1, label=f"IZCT ({th['IZCT']:.2f})")
    a2.set_ylabel("ZCR")
    a2.set_ylim(0, max(0.75, np.max(f["zcr"][sel]) + 0.1))
    a2.legend(loc="upper right", fontsize=7.5, frameon=False)
    a3.fill_between(t[sel], 0, v.mask[:len(t)][sel].astype(float), step="mid", color=COLORS[key], alpha=0.8)
    a3.set_yticks([0, 1], ["Silence", "Parole"])
    a3.set_xlabel("Temps (s)")
    fig.tight_layout()
    return fig


def plot_timeline(res):
    """Chronologie de l'appel : qui parle quand, chevauchements et blancs."""
    rows = [("Agent", res.timeline["agent_seul"] + res.timeline["chevauchement"], C_AGENT),
            ("Client", res.timeline["client_seul"] + res.timeline["chevauchement"], C_CLIENT),
            ("Chevauchement", res.timeline["chevauchement"], C_OVER),
            ("Dead air ≥ %gs" % 3, res.timeline["dead_air"], C_DEAD)]
    fig, ax = plt.subplots(figsize=(11, 2.3))
    for i, (lab, segs, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.broken_barh([(a, b - a) for a, b in segs], (y - 0.35, 0.7), facecolors=col)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(0, res.audio.duration)
    ax.set_xlabel("Temps (s)")
    ax.set_title("Chronologie de l'appel — dynamique des échanges")
    ax.grid(axis="x", color="#E5E7EB", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_energy(res):
    """Évolution de l'énergie moyenne de la voix (fenêtres de 5 s)."""
    fig, ax = plt.subplots(figsize=(11, 2.6))
    for who in ("agent", "client"):
        t, e = res.energy[who]
        ax.plot(t, e, marker="o", ms=3.5, lw=1.6, color=COLORS[who], label=LABELS[who])
        ok = ~np.isnan(e)
        if ok.sum() >= 3:
            p = np.polyfit(t[ok], e[ok], 1)
            ax.plot(t[ok], np.polyval(p, t[ok]), ls="--", lw=1, color=COLORS[who], alpha=0.7)
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Énergie parole (dB)")
    ax.set_title("Évolution de l'énergie acoustique moyenne (pointillés = tendance)")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def plot_distribution(res):
    """Répartition du temps d'appel (barre empilée)."""
    k = res.kpis
    tot = k["duree_appel_s"]
    over = k["chevauchement_s"] or 0.0
    parts = [("Agent seul", k["temps_parole_agent_s"] - over, C_AGENT),
             ("Client seul", k["temps_parole_client_s"] - over, C_CLIENT),
             ("Chevauchement", over, C_OVER),
             ("Silence", k["silence_mutuel_s"], "#D1D5DB")]
    fig, ax = plt.subplots(figsize=(11, 1.35))
    left = 0
    for lab, v, col in parts:
        pct = 100 * v / tot if tot else 0
        ax.barh(0, pct, left=left, color=col, edgecolor="white", height=0.6)
        if pct > 6:
            ax.text(left + pct / 2, 0, f"{lab}\n{pct:.0f} %", ha="center", va="center",
                    color="white" if col != "#D1D5DB" else C_TXT, fontsize=8.5, fontweight="bold")
        left += pct
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("% de la durée de l'appel")
    ax.set_title("Répartition du temps de l'appel")
    fig.tight_layout()
    return fig


def plot_evolution(res):
    """Évolution des parts de parole et de silence par fenêtre (agrégation statistique)."""
    ev = res.stats["evolution"]
    t = np.array(ev["temps_s"])
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.plot(t, ev["pct_parole_agent"], marker="o", ms=3.5, lw=1.6, color=C_AGENT, label="Parole agent")
    ax.plot(t, ev["pct_parole_client"], marker="o", ms=3.5, lw=1.6, color=C_CLIENT, label="Parole client")
    ax.plot(t, ev["pct_silence"], marker="o", ms=3.5, lw=1.6, color=C_DEAD, label="Silence mutuel")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel(f"% par fenêtre de {ev['fenetre_s']:.0f} s")
    ax.set_title("Évolution des parts de parole et de silence au cours de l'appel")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.tight_layout()
    return fig


def save_all(res, out_dir):
    import os
    os.makedirs(out_dir, exist_ok=True)
    figs = {
        "1_signal_vad.png": plot_waveforms(res),
        "2_vad_agent.png": plot_vad_features(res, "agent"),
        "3_chronologie.png": plot_timeline(res),
        "4_energie.png": plot_energy(res),
        "5_repartition.png": plot_distribution(res),
        "6_evolution_parole.png": plot_evolution(res),
    }
    if res.audio.is_stereo:
        figs["2b_vad_client.png"] = plot_vad_features(res, "client")
    paths = []
    for name, fig in figs.items():
        p = os.path.join(out_dir, name)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths
