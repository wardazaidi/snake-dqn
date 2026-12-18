# Learning Worlds — Snake DQN

## 1. Problème et système

Nous étudions le contrôle autonome du jeu Snake sur une grille de 10×10. L'agent choisit à chaque étape une action relative à sa direction : continuer, tourner à droite ou tourner à gauche. Son objectif est de collecter le plus de pommes possible sans entrer en collision avec les murs ou son propre corps. Le système est développé avec un environnement Python et une visualisation Pygame.

## 2. Entrées, sorties et méthodes

L'observation Basic contient 11 valeurs : trois indicateurs de danger, quatre valeurs de direction et quatre indicateurs de position relative de la nourriture. L'observation Rich ajoute quatre distances normalisées aux murs, soit 15 valeurs. Le modèle est un DQN à deux couches cachées de 128 neurones avec ReLU et trois sorties Q. L'apprentissage utilise l'epsilon-greedy, l'Experience Replay, un réseau cible et Adam.

Deux baselines non profondes sont utilisées : Random choisit une action uniformément au hasard ; Greedy choisit parmi les actions sûres celle qui réduit le plus la distance de Manhattan à la nourriture.

## 3. Protocole expérimental

Hypothèse : l'ajout des distances aux murs dans la représentation Rich améliore le score moyen et/ou réduit les collisions par rapport à Basic. Seule la représentation de l'état change ; l'architecture et les hyperparamètres sont identiques. Les deux modèles sont entraînés avec les mêmes graines et le même nombre d'épisodes. Chaque politique est évaluée sur les mêmes graines de [N] épisodes indépendants.

Métriques : score moyen ± écart-type, médiane, meilleur score, nombre moyen de pas, taux de collision, taux de famine et taux de victoire. Les résultats détaillés sont conservés dans `episode_results.csv` et `metrics.json`.

## 4. Résultats

**Remplacer ce texte par les valeurs réellement obtenues.**

| Politique | Score moyen ± écart-type | Collision | Famine | Victoire |
|---|---:|---:|---:|---:|
| Random | À mesurer | À mesurer | À mesurer | À mesurer |
| Greedy | À mesurer | À mesurer | À mesurer | À mesurer |
| DQN Basic | À mesurer | À mesurer | À mesurer | À mesurer |
| DQN Rich | À mesurer | À mesurer | À mesurer | À mesurer |

Insérer ici les graphiques `comparison.png`, `termination_rates.png` et `training_curves.png`.

## 5. Discussion, limites et améliorations

Interpréter les résultats observés sans supposer que Rich est nécessairement meilleur. Discuter de la stabilité entre graines, de la différence avec les baselines et des comportements visibles. Les observations ne représentent pas intégralement le corps du serpent ; le DQN peut donc manquer d'information sur les culs-de-sac. La baseline Greedy est myope et peut également se piéger. Des améliorations possibles sont une observation spatiale de la grille, une récompense mieux étudiée, davantage de graines d'entraînement et des tests sur des tailles de grille non vues.
