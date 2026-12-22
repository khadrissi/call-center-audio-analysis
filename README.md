# Sujet 28 — Call Center Audio Analysis (analyse audio d'appels)

Pipeline 100 % CPU qui analyse un enregistrement d'appel et en déduit la **dynamique de la conversation** : qui parle, combien de temps, les silences, les blancs (« dead air »), les chevauchements, les interruptions et l'évolution de l'énergie de la voix. Il en tire aussi un **score de qualité indicatif**.

## Les 4 étapes (et la correspondance avec le cahier des charges)

| Phase du cahier des charges | Ce qui est fait | Fichiers |
|---|---|---|
| 1. Prétraitement : démultiplexage des canaux (Agent / Client) | Stéréo → 2 canaux (gauche = Agent, droite = Client), ou mono ; 16 kHz, suppression DC, normalisation du gain, trames de 20 ms (pas 10 ms) | `src/preprocessing.py` |
| 2. Extraction de caractéristiques : détection de silence (VAD) + évolution de l'énergie moyenne | Énergie à court terme (STE, dB), taux de passage par zéro (ZCR) ; **VAD à double seuil adaptatif** (profil de bruit appris par canal → ITL / ITU / IZCT, lissage, anti-diaphonie) ; énergie moyenne de la parole par fenêtre de 5 s et sa tendance | `src/features.py`, `src/vad.py` (+ `src/diarization.py` si mono : MFCC + K-Means) |
| 3. Apprentissage : modélisation et agrégation statistique des indicateurs temporels | Indicateurs métiers (temps de parole, silences, dead air, chevauchements, tours de parole...) **et** statistiques de leurs distributions (moyenne, médiane, écart-type, p90 des interventions, pauses, temps de réponse) + évolution par fenêtre de 5 s et tendances | `src/analytics.py`, `src/aggregation.py` |
| 4. Reconnaissance : dynamique d'appel + indicateurs textuels | Règles métier → alertes et score /100 ; **classification de la dynamique** (équilibre, rythme, tension, qualité globale) ; **synthèse textuelle en français** (pourcentage de parole, durée des silences...) | `src/analytics.py`, `src/dynamics.py` |

> Remarque : le modèle appris dans ce projet est la distribution du bruit de chaque canal (qui fixe les seuils du VAD) ; il n'y a pas de réseau de neurones. Le VAD est calculé avec ses seuils appris, ce qui le rend « adaptatif ».

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
```

## Utilisation

```bash
# 1) Analyser un appel (rapport JSON + 6 graphiques dans results/)
python main.py data/appel_tendu_stereo.wav --out results/appel_tendu

# 2) Analyser tout un dossier -> results/batch/recapitulatif.csv
python main.py data --out results/batch

# 3) Démo interactive (navigateur) : synthèse textuelle + onglet Statistiques
streamlit run app.py

# 4) Évaluer le VAD par rapport à la vérité terrain
python evaluate.py data/appel_tendu_stereo.wav data/appel_tendu_verite_terrain.npz
```

Options : `--agent-channel 1` si l'agent est sur le canal droit ; `--dead-air 5` pour changer le seuil de blanc.

## Données

* `data/` contient 2 **appels simulés** (calme / tendu) construits avec de vraies voix LibriSpeech, en stéréo et en mono, avec leur **vérité terrain**. Pour les régénérer : `python -m tools.make_demo_call --agent voixA.ogg --client voixB.ogg --out data`.
* Pour le jeu Kaggle *Customer Support Audio Call Dataset* : téléchargez-le, placez les fichiers audio dans un dossier puis lancez `python main.py <dossier> --out results/kaggle`. Les fichiers stéréo sont séparés par canal ; les fichiers mono passent automatiquement par la diarisation.

## Résultats obtenus (appels simulés)

| Appel | VAD F1 agent | VAD F1 client | Score |
|---|---|---|---|
| Calme — stéréo | 0,965 | 0,995 | 100/100 |
| Tendu — stéréo | 0,957 | 0,996 | 55/100 (3 interruptions, 2 dead air, réponse lente, énergie client en hausse) |
| Tendu — mono + diarisation | 0,834 | 0,879 | 90/100 (interruptions non mesurables en mono ; temps de réponse et tendance d'énergie sous les seuils des règles) |

## Limites

* L'énergie de la voix n'est **pas** une détection d'émotion : c'est un simple indice acoustique.
* En mono, on ne peut pas mesurer les chevauchements, et la diarisation par K-Means se trompe quand les deux voix sont proches.
* Les seuils des règles métier (70 %, 3 s, 2 s...) sont des valeurs de départ à calibrer avec le métier.
