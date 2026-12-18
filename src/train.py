"""Train DQN Snake agents with reproducible random seeds."""

from __future__ import annotations
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

# import relatif si lancé comme module (python -m src.train),
# sinon fallback sur import direct (python src/train.py)
try:
    from .dqn import DQNAgent
    from .env import SnakeEnv
except ImportError:
    from dqn import DQNAgent
    from env import SnakeEnv


def seed_everything(seed: int) -> None:
    # on seed TOUT (python, numpy, torch CPU/GPU) pour que deux runs
    # avec le même seed donnent exactement les mêmes résultats.
    # C'est indispensable pour comparer basic vs rich sans bruit de hasard.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(feature_set: str, episodes: int, seed: int, out_dir: Path) -> Path:
    seed_everything(seed)
    # grid_size=10 fixe pour toute l'étude (pareil dans evaluate/experiment)
    env = SnakeEnv(grid_size=10, feature_set=feature_set, seed=seed)
    # obs_size dépend du feature_set -> l'agent s'adapte automatiquement
    # (11 pour basic, 15 pour rich)
    agent = DQNAgent(obs_size=env.obs_size)
    log_path = out_dir / f"train_{feature_set}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    # on écrit un CSV par feature_set : pratique pour tracer les courbes
    # d'apprentissage dans evaluate.py (plot_training)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "score", "steps", "epsilon", "mean_loss", "reason"])
        scores = []  # pour la moyenne glissante affichée dans les logs

        for ep in range(1, episodes + 1):
            # seed = seed + ep : chaque épisode a sa propre séquence de foods
            # mais c'est reproductible (même seed global -> mêmes foods)
            state = env.reset(seed=seed + ep)
            done = False
            ep_losses = []  # pour moyenner la loss sur l'épisode
            while not done:
                action = agent.act(state)
                result = env.step(action)
                # on stocke la transition AVANT d'apprendre
                # (sinon learn() ne verrait jamais la dernière transition)
                agent.remember(state, action, result.reward, result.obs, result.done)
                loss = agent.learn()
                # learn() retourne None tant que le buffer est trop petit
                if loss is not None:
                    ep_losses.append(loss)
                state = result.obs
                done = result.done

            scores.append(env.score)
            # si l'épisode a été trop court pour apprendre (buffer vide),
            # mean_loss = 0 par convention
            mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
            writer.writerow([
                ep, env.score, env.steps, f"{agent.epsilon:.5f}",
                f"{mean_loss:.7f}", result.info["reason"]
            ])
            # log toutes les 50 épisodes (pas plus, sinon ça spam le terminal)
            if ep % 50 == 0:
                print(
                    f"[{feature_set}] episode {ep}/{episodes} | "
                    f"mean score (last 50)={np.mean(scores[-50:]):.2f} | "
                    f"epsilon={agent.epsilon:.3f}"
                )

    # sauvegarde des poids à la fin de l'entraînement
    # (path = out_dir/dqn_<feature>.pt, réutilisé par evaluate.py et demo.py)
    weights = out_dir / f"dqn_{feature_set}.pt"
    agent.save(weights)
    print(f"Saved model: {weights}")
    print(f"Saved training log: {log_path}")
    return weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    # --features both = entraîne les 2 (basic puis rich) dans le même appel
    parser.add_argument("--features", choices=["basic", "rich", "both"], default="both")
    parser.add_argument("--out", type=str, default="models")
    args = parser.parse_args()
    out_dir = Path(args.out)
    feature_sets = ["basic", "rich"] if args.features == "both" else [args.features]
    for feature_set in feature_sets:
        train(feature_set, args.episodes, args.seed, out_dir)


if __name__ == "__main__":
    main()