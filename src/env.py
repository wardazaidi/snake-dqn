"""Snake grid environment with basic and rich observation encodings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# actions : 0=continuer, 1=tourner droite, 2=tourner gauche
KEEP, TURN_RIGHT, TURN_LEFT = 0, 1, 2
# directions (sens horaire) : 0=droite, 1=bas, 2=gauche, 3=haut
RIGHT, DOWN, LEFT, UP = 0, 1, 2, 3
# delta (dx, dy) associé à chaque direction
DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass
class StepResult:
    # ce que step() retourne : c'est plus lisible qu'un tuple
    obs: np.ndarray
    reward: float
    done: bool
    info: dict


class SnakeEnv:
    def __init__(
        self,
        grid_size: int = 10,
        feature_set: str = "basic",
        max_steps_without_food: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if grid_size < 3:
            raise ValueError("grid_size must be at least 3")
        if feature_set not in ("basic", "rich"):
            raise ValueError("feature_set must be 'basic' or 'rich'")
        self.grid_size = grid_size
        self.feature_set = feature_set
        # par défaut 2 * taille de grille = 200 pas sans manger
        # (sinon le serpent peut tourner en rond indéfiniment, testé...)
        self.max_steps_without_food = (
            max_steps_without_food
            if max_steps_without_food is not None
            else grid_size * grid_size * 2
        )
        # rng dédié à l'env (pas le np.random global) pour la reproductibilité
        self.rng = np.random.default_rng(seed)
        self.reset()

    @property
    def obs_size(self) -> int:
        # basic=11 features, rich=15 (+4 distances aux murs)
        return 11 if self.feature_set == "basic" else 15

    @property
    def action_size(self) -> int:
        return 3

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            # re-seed si demandé (utile pour les épisodes d'éval)
            self.rng = np.random.default_rng(seed)
        mid = self.grid_size // 2
        self.direction = RIGHT
        # serpent de longueur 2 au centre, orienté vers la droite
        # (case (mid-1, mid) = queue, (mid, mid) = tête)
        self.snake = [(mid - 1, mid), (mid, mid)]
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self._place_food()
        return self._observe()

    def step(self, action: int) -> StepResult:
        if action not in (KEEP, TURN_RIGHT, TURN_LEFT):
            raise ValueError(f"Invalid action: {action}")

        # 1) on tourne d'abord (l'action affecte la direction AVANT d'avancer)
        self.direction = self._turn(self.direction, action)
        head_x, head_y = self.snake[-1]
        dx, dy = DELTAS[self.direction]
        new_head = (head_x + dx, head_y + dy)

        self.steps += 1
        self.steps_since_food += 1
        prev_dist = self._manhattan(self.snake[-1], self.food)
        will_eat = new_head == self.food

        # In standard Snake, the tail moves away on a non-eating step.
        # Entering its current cell is therefore legal only when not eating.
        # traduction : si on mange PAS, la queue avance donc sa case est libre.
        # Si on mange, la queue reste -> collision si on marche dessus.
        died = self._is_collision(new_head, tail_vacates=not will_eat)
        if died:
            return StepResult(
                self._observe(), -10.0, True,
                {"score": self.score, "reason": "collision"},
            )

        # 2) on ajoute la nouvelle tête
        self.snake.append(new_head)
        if will_eat:
            self.score += 1
            self.steps_since_food = 0
            reward = 10.0
            # victoire si le serpent remplit toute la grille (très rare)
            if len(self.snake) >= self.grid_size * self.grid_size:
                return StepResult(
                    self._observe(), reward, True,
                    {"score": self.score, "reason": "win"},
                )
            self._place_food()
        else:
            # 3) si on n'a pas mangé, on retire la queue (le serpent avance)
            self.snake.pop(0)
            new_dist = self._manhattan(new_head, self.food)
            # reward shaping : +/- 0.1 selon si on se rapproche ou pas
            # ça aide pas mal la convergence au début (sinon le réseau
            # ne comprend pas qu'il faut aller vers la bouffe avant
            # d'avoir eu une récompense +10, ce qui peut prendre longtemps)
            reward = 0.1 if new_dist < prev_dist else -0.1

        # famine : trop de pas sans manger -> mort
        if self.steps_since_food >= self.max_steps_without_food:
            return StepResult(
                self._observe(), -10.0, True,
                {"score": self.score, "reason": "starve"},
            )

        return StepResult(
            self._observe(), reward, False,
            {"score": self.score, "reason": "ok"},
        )

    def cells(self) -> dict:
        # utilitaire pour le debug / l'affichage (pas utilisé dans step)
        return {
            "grid": self.grid_size,
            "snake": list(self.snake),
            "food": self.food,
            "direction": self.direction,
            "score": self.score,
        }

    @staticmethod
    def _manhattan(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Return Manhattan distance between two grid positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def _place_food(self) -> None:
        occupied = set(self.snake)
        # liste des cases libres, puis tirage uniforme dedans
        # (plus propre qu'un rejet : on est sûr de trouver en un seul tirage)
        free = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in occupied
        ]
        if not free:
            # grille pleine -> pas de place, on laisse food tel quel
            # (le cas est déjà géré par la condition de victoire dans step)
            return
        self.food = free[int(self.rng.integers(0, len(free)))]

    def _turn(self, direction: int, action: int) -> int:
        # rotation : +1 = droite (sens horaire), -1 = gauche
        if action == TURN_RIGHT:
            return (direction + 1) % 4
        if action == TURN_LEFT:
            return (direction - 1) % 4
        return direction

    def _is_collision(
        self, pos: Tuple[int, int], tail_vacates: bool = False
    ) -> bool:
        x, y = pos
        # murs
        if x < 0 or y < 0 or x >= self.grid_size or y >= self.grid_size:
            return True
        # corps : si la queue va se libérer (tail_vacates=True), on l'exclut
        # de la liste des cases occupées -> on peut marcher dessus
        occupied = self.snake[:-1] if tail_vacates else self.snake
        return pos in occupied

    def _point_in_dir(
        self, origin: Tuple[int, int], direction: int
    ) -> Tuple[int, int]:
        # case voisine dans une direction donnée (sans vérif de collision)
        dx, dy = DELTAS[direction]
        return origin[0] + dx, origin[1] + dy

    def _danger(self, direction: int) -> float:
        nxt = self._point_in_dir(self.snake[-1], direction)
        # Conservative observation: the tail is considered occupied.
        # (le réseau ne sait pas si la queue va bouger ou pas, donc on
        #  préfère être pessimiste : si la case est occupée par la queue,
        #  on dit "danger" même si elle va peut-être se libérer)
        return 1.0 if self._is_collision(nxt) else 0.0

    def _observe(self) -> np.ndarray:
        head = self.snake[-1]
        # 3 directions relatives au serpent (pour que l'obs soit
        # indépendante de l'orientation absolue, plus facile à apprendre)
        dir_straight = self.direction
        dir_right = (self.direction + 1) % 4
        dir_left = (self.direction - 1) % 4

        food_x, food_y = self.food
        hx, hy = head
        # 4 booléens pour la position relative de la food
        food_left = 1.0 if food_x < hx else 0.0
        food_right = 1.0 if food_x > hx else 0.0
        food_up = 1.0 if food_y < hy else 0.0
        food_down = 1.0 if food_y > hy else 0.0

        # one-hot de la direction absolue (4 dims)
        dir_onehot = [0.0, 0.0, 0.0, 0.0]
        dir_onehot[self.direction] = 1.0

        # vecteur "basic" : 3 dangers + 4 one-hot + 4 food = 11 features
        basic = np.array(
            [
                self._danger(dir_straight),
                self._danger(dir_right),
                self._danger(dir_left),
                *dir_onehot,
                food_left,
                food_right,
                food_up,
                food_down,
            ],
            dtype=np.float32,
        )
        if self.feature_set == "basic":
            return basic

        # features "rich" : +4 distances normalisées aux murs
        # (normalisées par grid_size-1 pour rester dans [0, 1]
        #  -> évite que le réseau ait à gérer des échelles différentes)
        n = float(self.grid_size - 1)
        wall_r = (n - hx) / n
        wall_l = hx / n
        wall_d = (n - hy) / n
        wall_u = hy / n
        extra = np.array([wall_r, wall_l, wall_d, wall_u], dtype=np.float32)
        return np.concatenate([basic, extra])