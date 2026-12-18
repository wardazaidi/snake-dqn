# Learning Worlds — Snake DQN

Projet de Deep Reinforcement Learning : un agent apprend à jouer à Snake sur une grille 10×10 avec un Deep Q-Network (DQN). Le dépôt compare deux représentations d'observation (**Basic**, 11 variables ; **Rich**, 15 variables) et deux références non-DL (**Random**, **Greedy**).

## 1. Installation

Python 3.9 ou supérieur est requis.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloque l'activation, utilisez directement `.venv\Scripts\python.exe` à la place de `python`.

## 2. Vérifier l'environnement

```powershell
python -m unittest discover -s tests -v
```

## 3. Entraînement

```powershell
python -m src.train --episodes 600 --features both --seed 42
```

Fichiers générés dans `models/` :
- `dqn_basic.pt`, `dqn_rich.pt` : poids des agents ;
- `train_basic.csv`, `train_rich.csv` : historique par épisode.

Les deux variantes partagent la même architecture et les mêmes hyperparamètres ; seule la représentation de l'observation change.

## 4. Évaluation

```powershell
python -m src.evaluate --episodes 100 --seed 2024
```

Sorties dans `results/` : `metrics.json`, `episode_results.csv`, `comparison.png`, `termination_rates.png`, `training_curves.png`.

## 5. Étude expérimentale multi-graines

```powershell
python -m src.experiment --episodes 600 --eval-episodes 100 --seeds 11 22 33 44 55
```

Résultats dans `results/experiment/` :
- `metrics_by_seed.json` : mesures par répétition ;
- `aggregate_metrics.json` : moyennes inter-graines, variabilité et taux de terminaison ;
- `all_episodes.csv` : données par épisode.

## 6. Démonstration graphique

```powershell
python -m src.demo --controller dqn --features basic
python -m src.demo --controller dqn --features rich
python -m src.demo --controller greedy
python -m src.demo --controller random
python -m src.demo --controller human
```

Contrôles en mode humain : flèche droite ou D pour tourner à droite ; flèche gauche ou A pour tourner à gauche ; R pour recommencer ; fermer la fenêtre pour quitter.

## 7. Définition du problème

- **Entrée (Basic, 11)** : dangers devant/droite/gauche (3), direction one-hot (4), position de la nourriture gauche/droite/haut/bas (4).
- **Entrée (Rich, 15)** : Basic + 4 distances normalisées aux murs.
- **Sortie** : 3 valeurs Q → continuer, tourner à droite, tourner à gauche.
- **Récompense** : +10 pour une pomme, ±0.1 selon l'évolution de la distance de Manhattan, −10 en cas de collision ou de famine.
- **Objectif** : maximiser le retour cumulé actualisé \(G_t=\sum_k \gamma^k r_{t+k}\), avec \(\gamma=0.9\).

## 8. Modèle et apprentissage

DQN avec réseau entièrement connecté 128–128 (ReLU) et trois sorties Q. Replay buffer de 50 000 transitions, réseau cible synchronisé tous les 250 pas d'apprentissage, ε-greedy décroissant de 1 à 0.02 sur 8 000 pas, Adam (`lr=1e-3`), perte MSE, gradient clipping à 1.0.

## 9. Hypothèse et protocole

**Hypothèse H1** : ajouter les 4 distances aux murs (Rich) améliore le score et/ou la stabilité face à Basic.

Variable indépendante : représentation de l'observation. Variables contrôlées : architecture, hyperparamètres, taille de grille (10×10), nombre d'épisodes d'entraînement (600), graines. Évaluation sur 100 épisodes, graines 12024–12123 identiques pour toutes les politiques ; DQN évalué en mode greedy.

## 10. Résultats

Évaluation sur 100 épisodes (seed 2024) :

| Politique | Score moy. | Écart-type | Médiane | Max | Pas moy. | Collision |
|---|---|---|---|---|---|---|
| Random    | 0.12  | 0.36 | 0.0  | 2  | 20.55  | 1.00 |
| Greedy    | 18.65 | 6.57 | 18.0 | 37 | 147.84 | 1.00 |
| DQN basic | 18.28 | 6.65 | 18.0 | 36 | 147.17 | 1.00 |
| DQN rich  | 18.78 | 5.50 | 18.5 | 31 | 151.61 | 1.00 |

Tous les épisodes se terminent par collision (`starve_rate = 0`, `win_rate = 0`). Le DQN atteint le niveau du greedy sans le dépasser significativement. Rich obtient la meilleure moyenne et l'écart-type le plus faible, mais l'écart avec Basic reste modeste au regard des variances.

Figures : `results/comparison.png`, `results/training_curves.png`.

## 11. Limites

L'observation vectorielle ne décrit pas le corps du serpent : certains états distincts sont partiellement confondus. Greedy est myope et peut s'enfermer dans des culs-de-sac. Le DQN reste sensible à la graine et à la durée d'entraînement. Les résultats obtenus sur grille 10×10 ne garantissent pas la généralisation à d'autres tailles.

## 12. Livrables

- `report/rapport.pdf` — rapport (2 pages).
- `report/demo.mp4` — vidéo de démonstration.
- `src/` — environnement, agent, entraînement, évaluation, expérience multi-graines, démonstration, baselines.
- `models/` — poids entraînés (`dqn_basic.pt`, `dqn_rich.pt`) et journaux d'entraînement.
- `results/` — métriques JSON, résultats CSV, figures.
- `tests/` — tests unitaires.

## 13. Reproductibilité

```powershell
python -m src.train --episodes 600 --features both --seed 42
python -m src.evaluate --episodes 100 --seed 2024
python -m src.experiment --episodes 600 --eval-episodes 100 --seeds 11 22 33 44 55
```