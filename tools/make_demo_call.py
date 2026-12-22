"""
Génère des APPELS SIMULÉS stéréo (Agent = gauche, Client = droite) à partir de
vraies voix LibriSpeech, avec une VÉRITÉ TERRAIN connue pour évaluer le VAD.

Réalisme ajouté : souffle de ligne, ronflement 50 Hz, diaphonie (écho de
l'autre voix à -26 dB), un « dead air » (mise en attente), des interruptions.

Usage :
    python tools/make_demo_call.py --agent voixA.ogg --client voixB.ogg --out data/
"""
import argparse
import json
import os

import numpy as np
import librosa
import soundfile as sf

SR = 16_000


def utterances(path, max_len=4.5):
    """Découpe une voix en « phrases » (intervalles non silencieux regroupés)."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    iv = librosa.effects.split(y, top_db=32)
    out, cur = [], None
    for a, b in iv:
        if cur is None:
            cur = [a, b]
        elif (b - cur[0]) / SR <= max_len and (a - cur[1]) / SR < 0.5:
            cur[1] = b
        else:
            out.append(y[cur[0]:cur[1]])
            cur = [a, b]
    if cur:
        out.append(y[cur[0]:cur[1]])
    out = [u / (np.max(np.abs(u)) + 1e-9) * 0.7 for u in out if len(u) > 0.4 * SR]
    return out


def place(track, u, t, gain=1.0):
    i = int(t * SR)
    j = min(len(track), i + len(u))
    track[i:j] += gain * u[: j - i]
    return t + len(u) / SR  # fin


def build_call(agent_utts, client_utts, script, total_s):
    L = np.zeros(int(total_s * SR), dtype=np.float32)
    R = np.zeros_like(L)
    ia = ic = 0
    t = 0.5
    for kind, gap, gain in script:
        t += gap
        if kind == "A":
            end = place(L, agent_utts[ia % len(agent_utts)], t, gain); ia += 1
        else:
            end = place(R, client_utts[ic % len(client_utts)], t, gain); ic += 1
        t = end
    return L, R, t


def ground_truth(clean, hop_s=0.01):
    """Vérité terrain : intervalles non silencieux du signal PROPRE, lissés comme le VAD."""
    iv = librosa.effects.split(clean, top_db=35, frame_length=320, hop_length=160)
    n = int(len(clean) / SR / hop_s)
    m = np.zeros(n, dtype=bool)
    for a, b in iv:
        m[int(a / SR / hop_s):int(b / SR / hop_s)] = True
    # même lissage que le VAD : pauses < 300 ms comblées, bouts < 150 ms supprimés
    from src.vad import fill_short_gaps, remove_short_runs
    m = remove_short_runs(fill_short_gaps(m, 30), 15)
    return m


def add_line_conditions(L, R, rng, crosstalk=0.05, noise_db=-48):
    cL, cR = L.copy(), R.copy()
    t = np.arange(len(L)) / SR
    hum = 0.004 * np.sin(2 * np.pi * 50 * t)
    nL = rng.normal(0, 10 ** (noise_db / 20), len(L))
    nR = rng.normal(0, 10 ** (noise_db / 20), len(R))
    L = cL + crosstalk * cR + nL + hum
    R = cR + crosstalk * cL + nR + 0.6 * hum
    return L.astype(np.float32), R.astype(np.float32)


# Script : (qui, pause_avant_en_s, gain). Une pause NÉGATIVE = chevauchement / interruption.
SCRIPT_CALME = [
    ("A", 0.0, 1.0), ("C", 0.6, 0.9), ("A", 0.5, 1.0), ("C", 0.7, 0.9), ("C", 0.4, 0.9),
    ("A", 0.6, 1.0), ("C", 0.5, 0.9), ("A", 0.8, 1.0), ("A", 0.3, 1.0), ("C", 0.6, 0.9),
    ("A", 0.5, 1.0), ("C", 0.7, 0.9), ("A", 0.6, 1.0), ("C", 0.5, 0.9), ("A", 0.4, 1.0),
]

SCRIPT_TENDU = [
    ("A", 0.0, 1.0), ("C", 0.5, 0.6), ("A", 1.8, 1.0), ("C", 0.6, 0.65),
    ("A", -1.2, 1.0),                      # l'agent coupe la parole
    ("C", 0.4, 0.7), ("A", 2.5, 1.0),      # réponse lente
    ("C", 6.5, 0.75),                      # mise en attente = dead air
    ("A", -1.0, 1.0),                      # interruption
    ("A", 0.2, 1.0), ("A", 0.2, 1.0),      # monologue de l'agent
    ("C", 0.4, 0.85), ("A", -1.1, 1.0),    # interruption
    ("C", 3.4, 0.95), ("C", 0.3, 1.0), ("A", 0.9, 1.0), ("C", 0.5, 1.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--client", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    A, C = utterances(args.agent), utterances(args.client)
    print(f"{len(A)} phrases agent, {len(C)} phrases client")

    for name, script in (("appel_calme", SCRIPT_CALME), ("appel_tendu", SCRIPT_TENDU)):
        L, R, end = build_call(A, C, script, total_s=200)
        n = int((end + 1.0) * SR)
        L, R = L[:n], R[:n]
        gtA, gtC = ground_truth(L), ground_truth(R)
        nL, nR = add_line_conditions(L, R, rng)
        peak = max(np.max(np.abs(nL)), np.max(np.abs(nR)))
        stereo = np.stack([nL, nR], axis=1) / peak * 0.9
        sf.write(os.path.join(args.out, f"{name}_stereo.wav"), stereo, SR, subtype="PCM_16")
        mono = (nL + nR) / 2
        sf.write(os.path.join(args.out, f"{name}_mono.wav"), mono / np.max(np.abs(mono)) * 0.9, SR, subtype="PCM_16")
        np.savez(os.path.join(args.out, f"{name}_verite_terrain.npz"), agent=gtA, client=gtC, hop_s=0.01)
        print(f"{name}: {n / SR:.1f} s")


if __name__ == "__main__":
    main()
