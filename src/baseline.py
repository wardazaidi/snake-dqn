"""Non-deep-learning baselines: random and greedy Manhattan."""

from __future__ import annotations
from typing import Tuple
import numpy as np

# import relatif si lancé comme module (python -m src.baseline),
# sinon fallback sur import direct (python src/baseline.py)
try:
    from .env import DELTAS, KEEP, TURN_LEFT, TURN_RIGHT, SnakeEnv
except ImportError:
    from env import DELTAS, KEEP, TURN_LEFT, TURN_RIGHT, SnakeEnv


def _apply(direction: int, action: int) -> int:
    # rotation de la direction : 0=droite, 1=bas, 2=gauche, 3=haut
    # (sens horaire, d'où le +1 pour tourner à droite)
    if action == TURN_RIGHT:
        return (direction + 1) % 4
    if action == TURN_LEFT:
        return (direction - 1) % 4
    return direction


def _next_head(env: SnakeEnv, action: int) -> Tuple[int, int]:
    # calcule la future position de la tête SANS modifier l'env
    # (utile pour tester une action avant de la jouer vraiment)
    heading = _apply(env.direction, action)
    hx, hy = env.snake[-1]
    dx, dy = DELTAS[heading]
    return hx + dx, hy + dy


def random_action(env: SnakeEnv) -> int:
    # baseline débile mais utile comme point de comparaison
    return int(np.random.randint(env.action_size))


def greedy_action(env: SnakeEnv) -> int:
    """Choose a safe action that most reduces Manhattan distance to food."""
    safe = []
    # on teste les 3 actions possibles
    for action in (KEEP, TURN_RIGHT, TURN_LEFT):
        nxt = _next_head(env, action)
        # piège classique : si on mange PAS, la queue avance donc sa case
        # se libère -> on peut marcher dessus. Si on mange, la queue reste
        # -> collision. J'ai mis un moment à capter ça...
        tail_vacates = nxt != env.food
        if not env._is_collision(nxt, tail_vacates=tail_vacates):
            dist = env._manhattan(nxt, env.food)
            safe.append((dist, action))
    if not safe:
        # aucune action sûre = coincé, on fait KEEP par défaut
        # (ça va probablement mourir mais bon, pas d'autre choix)
        return KEEP
    # tri par distance croissante, puis par action pour départager les égalités
    # (sinon le comportement dépend de l'ordre de la liste, pas reproductible)
    safe.sort(key=lambda item: (item[0], item[1]))
    return safe[0][1]