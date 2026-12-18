"""Quantitative evaluation of random, greedy and trained DQN policies."""

from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# import relatif si lancé comme module (python -m src.evaluate),
# sinon fallback sur import direct (python src/evaluate.py)
try:
    from .baseline import greedy_action, random_action
    from .dqn import DQNAgent
    from .env import SnakeEnv
except ImportError:
    from baseline import greedy_action, random_action
    from dqn import DQNAgent
    from env import SnakeEnv


def run_policy(env: SnakeEnv, choose, n_episodes: int, seed: int) -> list[dict]:
    rows = []
    # Seed the random baseline independently and reproducibly.
    # Attention : ça affecte aussi np.random.randint utilisé par random_action,
    # donc TOUTES les politiques évaluées dans le même run partagent ce seed.
    # C'est voulu : on veut comparer sur les MÊMES épisodes (mêmes foods placés).
    np.random.seed(seed)
    for i in range(n_episodes):
        # offset +10_000 pour que les seeds d'éval ne collisionnent pas
        # avec celles de l'entraînement (sinon biais de "déjà vu")
        env.reset(seed=seed + 10_000 + i)
        done = False
        while not done:
            action = choose(env)
            result = env.step(action)
            done = result.done
        rows.append({
            "episode": i + 1,
            "seed": seed + 10_000 + i,
            "score": env.score,
            "steps": env.steps,
            "reason": result.info["reason"],
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    scores = np.asarray([r["score"] for r in rows], dtype=float)
    steps = np.asarray([r["steps"] for r in rows], dtype=float)
    n = len(rows)
    if n == 0:
        raise ValueError("Cannot summarize an empty evaluation.")
    return {
        "n": n,
        "mean_score": float(scores.mean()),
        # ddof=1 = écart-type d'échantillon (pas population)
        # -> plus correct quand on a un échantillon de 100 épisodes
        "std_score": float(scores.std(ddof=1)) if n > 1 else 0.0,
        "median_score": float(np.median(scores)),
        "max_score": float(scores.max()),
        "mean_steps": float(steps.mean()),
        # taux de fin d'épisode : somme des booléens / n
        "starve_rate": sum(r["reason"] == "starve" for r in rows) / n,
        "collision_rate": sum(r["reason"] == "collision" for r in rows) / n,
        "win_rate": sum(r["reason"] == "win" for r in rows) / n,
    }


def load_agent(weights: Path, obs_size: int) -> DQNAgent:
    # helper : construit un agent avec la bonne taille d'obs et charge les poids
    # (obs_size dépend du feature_set, faut pas se tromper)
    agent = DQNAgent(obs_size=obs_size)
    agent.load(weights)
    return agent


def plot_comparison(stats: dict, out_dir: Path) -> None:
    # barplot avec barres d'erreur = écart-type
    names = list(stats)
    means = [stats[name]["mean_score"] for name in names]
    stds = [stats[name]["std_score"] for name in names]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(names, means, yerr=stds, capsize=5)
    ax.set_ylabel("Mean score (apples)")
    ax.set_title("Snake policy comparison (mean ± standard deviation)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=160)
    plt.close(fig)


def plot_rates(stats: dict, out_dir: Path) -> None:
    # barplot groupé : 3 barres par politique (collision/starve/win)
    names = list(stats)
    metrics = ["collision_rate", "starve_rate", "win_rate"]
    x = np.arange(len(names))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 5))
    for j, metric in enumerate(metrics):
        # décalage (j-1)*width pour centrer les 3 barres autour de x
        ax.bar(x + (j - 1) * width, [stats[n][metric] for n in names],
               width, label=metric.replace("_", " "))
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Episode proportion")
    ax.set_title("Episode termination reasons")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "termination_rates.png", dpi=160)
    plt.close(fig)


def plot_training(models_dir: Path, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    found = False
    for feature_set in ("basic", "rich"):
        path = models_dir / f"train_{feature_set}.csv"
        if not path.exists():
            # si le CSV n'existe pas, on skip (l'utilisateur n'a peut-être
            # entraîné qu'un seul feature_set)
            continue
        episodes, scores = [], []
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                episodes.append(int(row["episode"]))
                scores.append(float(row["score"]))
        if not scores:
            continue
        found = True
        # courbe brute très transparente : on voit la variance entre épisodes
        ax.plot(episodes, scores, alpha=0.18, label=f"{feature_set} raw")
        window = min(30, len(scores))
        # moyenne glissante (convolution par une fenêtre plate de 1/window)
        # -> lisse un peu les pics pour voir la tendance
        smooth = np.convolve(scores, np.ones(window) / window, mode="valid")
        ax.plot(episodes[window - 1:], smooth, label=f"{feature_set} moving average ({window})")
    if found:
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Score (apples)")
        ax.set_title("DQN training progress")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--models", type=str, default="models")
    parser.add_argument("--out", type=str, default="results")
    args = parser.parse_args()

    models_dir = Path(args.models)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats, all_rows = {}, {}
    env_basic = SnakeEnv(grid_size=10, feature_set="basic", seed=args.seed)

    # --- baselines ---
    # random et greedy sont TOUJOURS évalués (pas besoin de poids)
    all_rows["random"] = run_policy(env_basic, random_action, args.episodes, args.seed)
    all_rows["greedy"] = run_policy(env_basic, greedy_action, args.episodes, args.seed)
    stats["random"] = summarize(all_rows["random"])
    stats["greedy"] = summarize(all_rows["greedy"])

    # --- DQN basic ---
    basic_weights = models_dir / "dqn_basic.pt"
    rich_weights = models_dir / "dqn_rich.pt"
    if basic_weights.exists():
        agent = load_agent(basic_weights, env_basic.obs_size)
        # greedy=True : on veut évaluer la politique apprise,
        # pas un comportement aléatoire (sinon on évaluerait epsilon)
        all_rows["dqn_basic"] = run_policy(
            env_basic, lambda e: agent.act(e._observe(), greedy=True),
            args.episodes, args.seed
        )
        stats["dqn_basic"] = summarize(all_rows["dqn_basic"])

    # --- DQN rich ---
    # Attention : obs_size différent -> nouvel env obligatoire
    if rich_weights.exists():
        env_rich = SnakeEnv(grid_size=10, feature_set="rich", seed=args.seed)
        agent = load_agent(rich_weights, env_rich.obs_size)
        all_rows["dqn_rich"] = run_policy(
            env_rich, lambda e: agent.act(e._observe(), greedy=True),
            args.episodes, args.seed
        )
        stats["dqn_rich"] = summarize(all_rows["dqn_rich"])

    # --- sauvegarde ---
    (out_dir / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    with (out_dir / "episode_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "episode", "seed", "score", "steps", "reason"])
        for policy, rows in all_rows.items():
            for row in rows:
                writer.writerow([policy, row["episode"], row["seed"],
                                 row["score"], row["steps"], row["reason"]])

    # --- figures ---
    plot_comparison(stats, out_dir)
    plot_rates(stats, out_dir)
    plot_training(models_dir, out_dir)
    # print le JSON dans le terminal aussi, pratique pour vérifier vite
    print(json.dumps(stats, indent=2))
    print(f"Results saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()