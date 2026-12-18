"""Run the controlled Basic-vs-Rich experiment over multiple training seeds.

Example:
    python -m src.experiment --episodes 600 --eval-episodes 100 --seeds 11 22 33 44 55
This can take a long time. Results are written to results/experiment/.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .baseline import greedy_action, random_action
from .dqn import DQNAgent
from .env import SnakeEnv
from .evaluate import run_policy, summarize
from .train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # 600 épisodes x 2 features x 5 seeds = 6000 épisodes à entraîner
    # -> compter plusieurs heures selon la machine (à lancer en overnight)
    parser.add_argument("--episodes", type=int, default=600, help="training episodes per feature set and seed")
    parser.add_argument("--eval-episodes", type=int, default=100)
    # 5 seeds = minimum pour avoir un écart-type inter-seeds un peu fiable
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--models", default="models/experiment")
    parser.add_argument("--out", default="results/experiment")
    args = parser.parse_args()

    models_root, out_root = Path(args.models), Path(args.out)
    models_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    all_rows = []       # toutes les lignes brutes (pour le CSV final)
    per_run = {}        # stats résumées par (policy, seed)

    for seed in args.seeds:
        # un dossier par seed pour pas que les poids s'écrasent entre runs
        seed_dir = models_root / f"seed_{seed}"
        print(f"\n=== Training seed {seed} ===")

        # On entraîne basic PUIS rich avec le MÊME seed
        # -> comparaison appariée, c'est important pour l'analyse statistique
        for feature in ("basic", "rich"):
            weights = train(feature, args.episodes, seed, seed_dir)
            env = SnakeEnv(grid_size=10, feature_set=feature, seed=seed)
            agent = DQNAgent(obs_size=env.obs_size)
            agent.load(weights)
            # greedy=True : on évalue la politique finale, pas l'exploration
            rows = run_policy(
                env, lambda e, a=agent: a.act(e._observe(), greedy=True),
                args.eval_episodes, seed
            )
            key = f"dqn_{feature}_seed_{seed}"
            per_run[key] = summarize(rows)
            # on ajoute training_seed et policy à chaque ligne pour
            # pouvoir filtrer/regrouper dans le CSV plus tard
            for row in rows:
                all_rows.append({"training_seed": seed, "policy": f"dqn_{feature}", **row})

        # Baselines are evaluated once per training seed using the same episode seeds.
        # (= on réutilise les mêmes seeds d'épisodes que pour les DQN,
        #    sinon la comparaison serait biaisée par la chance des foods)
        env = SnakeEnv(grid_size=10, feature_set="basic", seed=seed)
        for name, chooser in (("random", random_action), ("greedy", greedy_action)):
            rows = run_policy(env, chooser, args.eval_episodes, seed)
            per_run[f"{name}_seed_{seed}"] = summarize(rows)
            for row in rows:
                all_rows.append({"training_seed": seed, "policy": name, **row})

    # --- agrégation multi-seeds ---
    # pour chaque policy, on moyenne les mean_score des différents seeds
    # et on calcule l'écart-type ENTRE seeds (mesure de la stabilité
    # de l'apprentissage, pas de la performance par épisode)
    aggregate = {}
    for policy in ("random", "greedy", "dqn_basic", "dqn_rich"):
        runs = [v for k, v in per_run.items() if k.startswith(policy + "_seed_")]
        aggregate[policy] = {
            "training_seeds": len(runs),
            "mean_of_seed_mean_scores": float(np.mean([r["mean_score"] for r in runs])),
            # ddof=1 : écart-type d'échantillon (on a 5 seeds, pas la population)
            "std_between_seed_mean_scores": float(np.std([r["mean_score"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
            "mean_collision_rate": float(np.mean([r["collision_rate"] for r in runs])),
            "mean_starve_rate": float(np.mean([r["starve_rate"] for r in runs])),
            "mean_win_rate": float(np.mean([r["win_rate"] for r in runs])),
            "mean_steps": float(np.mean([r["mean_steps"] for r in runs])),
        }

    # --- sauvegardes ---
    (out_root / "metrics_by_seed.json").write_text(json.dumps(per_run, indent=2), encoding="utf-8")
    (out_root / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    with (out_root / "all_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["training_seed", "policy", "episode", "seed", "score", "steps", "reason"])
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n=== Aggregate results (measured) ===")
    print(json.dumps(aggregate, indent=2))
    print(f"Saved results to: {out_root.resolve()}")


if __name__ == "__main__":
    main()