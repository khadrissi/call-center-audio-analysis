"""
Orchestration des 4 étapes du pipeline Call Center Audio Analysis.

    fichier audio
      -> [1] Prétraitement  (canaux Agent/Client, 16 kHz, normalisation, trames 20 ms)
      -> [2] Caractéristiques (STE, ZCR, énergie dans le temps)
      -> [3] VAD adaptatif à double seuil (+ anti-diaphonie, ou diarisation si mono)
      -> [4] Indicateurs métiers + règles -> rapport
"""
from dataclasses import dataclass, field

import numpy as np

from .preprocessing import preprocess, CallAudio
from .features import extract_frame_features, energy_over_time
from .vad import VADParams, double_threshold_vad, suppress_crosstalk
from .diarization import diarize_two_speakers
from .analytics import KPIParams, compute_kpis, evaluate_rules
from .aggregation import aggregate_call
from .dynamics import classify_dynamics, textual_summary


@dataclass
class PipelineConfig:
    frame_ms: float = 20.0
    hop_ms: float = 10.0
    agent_channel: int = 0
    vad: VADParams = field(default_factory=VADParams)
    kpi: KPIParams = field(default_factory=KPIParams)


@dataclass
class CallAnalysis:
    audio: CallAudio
    features: dict          # {"agent": {...}, "client": {...}} ou {"mixte": {...}}
    vad: dict               # {"agent": VADResult, ...}
    masks: dict             # {"agent": bool[], "client": bool[]}
    energy: dict            # {"agent": (t, dB), "client": (t, dB)}
    kpis: dict
    timeline: dict
    score: int
    alerts: list
    mode: str               # "stereo" ou "mono+diarisation"
    stats: dict = field(default_factory=dict)      # agrégation statistique (étape 3 du cahier des charges)
    dynamics: dict = field(default_factory=dict)   # classification de la dynamique (étape 4)
    summary: list = field(default_factory=list)    # synthèse textuelle en français (étape 4)


def analyze_call(path: str, cfg: PipelineConfig = PipelineConfig()) -> CallAnalysis:
    # [1] Prétraitement
    audio = preprocess(path, agent_channel=cfg.agent_channel)

    # [2] Caractéristiques par canal
    feats = {name: extract_frame_features(x, audio.sr, cfg.frame_ms, cfg.hop_ms)
             for name, x in audio.channels.items()}
    hop_s = cfg.hop_ms / 1000.0

    # [3] VAD
    vad = {name: double_threshold_vad(f["ste_db"], f["zcr"], hop_s, cfg.vad)
           for name, f in feats.items()}

    if audio.is_stereo:
        mode = "stereo"
        va, vc = suppress_crosstalk(vad["agent"], feats["agent"]["ste_db"],
                                    vad["client"], feats["client"]["ste_db"],
                                    hop_s, cfg.vad.crosstalk_margin_db)
        vad = {"agent": va, "client": vc}
        masks = {"agent": va.mask, "client": vc.mask}
        ste = {"agent": feats["agent"]["ste"], "client": feats["client"]["ste"]}
    else:
        mode = "mono+diarisation"
        m = vad["mixte"].mask
        a, c, _ = diarize_two_speakers(audio.channels["mixte"], audio.sr, m, hop_s)
        masks = {"agent": a, "client": c}
        ste = {"agent": feats["mixte"]["ste"], "client": feats["mixte"]["ste"]}

    n = min(len(v) for v in masks.values())
    masks = {k: v[:n] for k, v in masks.items()}

    energy = {who: energy_over_time(ste[who][:n], masks[who], hop_s, cfg.kpi.energy_window_s)
              for who in ("agent", "client")}

    # [4] Indicateurs métiers + règles
    kpis, timeline = compute_kpis(masks["agent"], masks["client"], hop_s, audio.duration,
                                  energy, cfg.kpi, stereo=audio.is_stereo)
    score, alerts = evaluate_rules(kpis)
    kpis["mode"] = mode
    kpis["score_qualite"] = score

    # Agrégation statistique + reconnaissance de la dynamique + synthèse textuelle
    stats = aggregate_call(masks["agent"], masks["client"], hop_s, cfg.kpi.energy_window_s)
    dynamics = classify_dynamics(kpis, score)
    summary = textual_summary(kpis, stats, dynamics, score, mode)

    return CallAnalysis(audio, feats, vad, masks, energy, kpis, timeline, score, alerts, mode,
                        stats, dynamics, summary)


def to_report(res: CallAnalysis) -> dict:
    """Résultat sérialisable en JSON."""
    def segs(s):
        return [[round(a, 2), round(b, 2)] for a, b in s]
    return {
        "fichier": res.audio.source,
        "mode": res.mode,
        "indicateurs": res.kpis,
        "score_qualite": res.score,
        "alertes": res.alerts,
        "dynamique": res.dynamics,
        "synthese_textuelle": res.summary,
        "statistiques": res.stats,
        "seuils_vad": {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                           for kk, vv in v.thresholds.items()} for k, v in res.vad.items()},
        "chronologie": {k: segs(v) for k, v in res.timeline.items()},
    }
