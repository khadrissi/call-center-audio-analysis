"""
Call Center Audio Analysis — script principal (ligne de commande).

Analyse d'un fichier :
    python main.py data/appel_tendu_stereo.wav --out results/appel_tendu

Analyse d'un dossier entier (un CSV récapitulatif est produit) :
    python main.py data/ --out results/batch

Options utiles :
    --agent-channel 1     si l'agent est sur le canal DROIT
    --dead-air 5          seuil de « blanc » en secondes (3 s par défaut)
"""
import argparse
import csv
import glob
import json
import os

from src.pipeline import PipelineConfig, analyze_call, to_report
from src.visualize import save_all

AUDIO_EXT = (".wav", ".mp3", ".ogg", ".flac", ".m4a")


def print_report(rep):
    k = rep["indicateurs"]
    print("=" * 64)
    print(f"Fichier : {os.path.basename(rep['fichier'])}   (mode : {rep['mode']})")
    print("-" * 64)
    lignes = [
        ("Durée de l'appel", f"{k['duree_appel_s']} s"),
        ("Parole agent", f"{k['temps_parole_agent_s']} s ({k['pct_parole_agent']} %)"),
        ("Parole client", f"{k['temps_parole_client_s']} s ({k['pct_parole_client']} %)"),
        ("Part de l'agent dans la conversation", f"{k['part_agent_dans_conversation']} %"),
        ("Ratio talk-to-listen agent", k["ratio_talk_to_listen_agent"]),
        ("Silence mutuel", f"{k['silence_mutuel_s']} s ({k['pct_silence']} %)"),
        ("Chevauchement", f"{k['chevauchement_s']} s" if k["chevauchement_s"] is not None else "n/a (mono)"),
        ("Dead air (>= 3 s)", f"{k['nb_dead_air']} fois, {k['duree_dead_air_s']} s"),
        ("Plus long silence", f"{k['plus_long_silence_s']} s"),
        ("Tours de parole", k["nb_tours_de_parole"]),
        ("Interruptions agent / client", f"{k['interruptions_par_agent']} / {k['interruptions_par_client']}"),
        ("Temps de réponse moyen agent", f"{k['temps_reponse_moyen_agent_s']} s"),
        ("Tendance énergie client", f"{k.get('tendance_energie_client_db_par_min')} dB/min"),
    ]
    for lab, val in lignes:
        print(f"  {lab:<38} {val}")
    print("-" * 64)
    print("-" * 64)
    print("  SYNTHÈSE TEXTUELLE")
    for line in rep["synthese_textuelle"]:
        print(f"   * {line}")
    print("-" * 64)
    print(f"  SCORE QUALITÉ INDICATIF : {rep['score_qualite']}/100")
    for a in rep["alertes"]:
        print(f"   ! (-{a['penalite']}) {a['message']}")
    print("=" * 64)


def run_one(path, out_dir, cfg, figures=True):
    res = analyze_call(path, cfg)
    rep = to_report(res)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "rapport.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    if figures:
        save_all(res, out_dir)
    return rep


def main():
    ap = argparse.ArgumentParser(description="Analyse audio d'appels de centre d'appels (CPU).")
    ap.add_argument("input", help="fichier audio ou dossier")
    ap.add_argument("--out", default="results")
    ap.add_argument("--agent-channel", type=int, default=0)
    ap.add_argument("--dead-air", type=float, default=3.0)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    cfg = PipelineConfig(agent_channel=args.agent_channel)
    cfg.kpi.dead_air_s = args.dead_air

    if os.path.isdir(args.input):
        files = sorted(f for f in glob.glob(os.path.join(args.input, "*")) if f.lower().endswith(AUDIO_EXT))
        rows = []
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            rep = run_one(f, os.path.join(args.out, name), cfg, not args.no_figures)
            print_report(rep)
            rows.append({"fichier": name, **{k: v for k, v in rep["indicateurs"].items()}})
        if rows:
            csv_path = os.path.join(args.out, "recapitulatif.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"\nRécapitulatif : {csv_path}")
    else:
        rep = run_one(args.input, args.out, cfg, not args.no_figures)
        print_report(rep)
        print(f"Rapport et figures dans : {args.out}")


if __name__ == "__main__":
    main()
