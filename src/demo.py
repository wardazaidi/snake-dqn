"""Visual Snake demo. Human, greedy, random, or trained DQN."""

from __future__ import annotations
import argparse
from pathlib import Path
import pygame

# import relatif si lancé comme module (python -m src.demo),
# sinon fallback sur import direct (python src/demo.py)
try:
    from .baseline import greedy_action, random_action
    from .dqn import DQNAgent
    from .env import KEEP, TURN_LEFT, TURN_RIGHT, SnakeEnv
except ImportError:
    from baseline import greedy_action, random_action
    from dqn import DQNAgent
    from env import KEEP, TURN_LEFT, TURN_RIGHT, SnakeEnv

# racine du projet, pour retrouver models/ même si on lance depuis src/
ROOT = Path(__file__).resolve().parents[1]

# taille d'une case + marge autour du plateau (en pixels)
CELL, MARGIN = 36, 24

# palette un peu sombre, ça rend mieux que le vert flashy par défaut
COLORS = {
    "bg": (18, 18, 24), "grid": (36, 36, 48),
    "snake": (80, 200, 120), "head": (40, 230, 140),
    "food": (230, 70, 80), "text": (230, 230, 235),
}


def human_action(keys, pending: int) -> int:
    # flèches OU ZQSD (d et a marchent aussi, plus pratique sur AZERTY)
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        return TURN_RIGHT
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        return TURN_LEFT
    # si aucune touche pressée, on garde l'action en attente
    return pending


def draw(screen, env: SnakeEnv, font, controller: str) -> None:
    g = env.grid_size
    # fond
    screen.fill(COLORS["bg"])
    # cadre du plateau
    board = pygame.Rect(MARGIN, MARGIN, g * CELL, g * CELL)
    pygame.draw.rect(screen, COLORS["grid"], board, width=1)
    # cases (légèrement plus petites que CELL pour laisser un gap)
    for x in range(g):
        for y in range(g):
            rect = pygame.Rect(MARGIN + x * CELL, MARGIN + y * CELL, CELL - 1, CELL - 1)
            pygame.draw.rect(screen, (28, 28, 38), rect)
    # food : carré arrondi, un peu en retrait des bords de case
    fx, fy = env.food
    food_rect = pygame.Rect(MARGIN + fx * CELL + 6, MARGIN + fy * CELL + 6, CELL - 13, CELL - 13)
    pygame.draw.rect(screen, COLORS["food"], food_rect, border_radius=6)
    # snake : la dernière case de la liste est la tête
    # (couleur différente pour qu'on voie où elle regarde)
    for i, (x, y) in enumerate(env.snake):
        color = COLORS["head"] if i == len(env.snake) - 1 else COLORS["snake"]
        body = pygame.Rect(MARGIN + x * CELL + 3, MARGIN + y * CELL + 3, CELL - 7, CELL - 7)
        pygame.draw.rect(screen, color, body, border_radius=6)
    # barre de statut en bas du plateau
    caption = f"Snake DQN | {controller} | score {env.score} | steps {env.steps}"
    screen.blit(font.render(caption, True, COLORS["text"]), (MARGIN, MARGIN + g * CELL + 10))
    pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser()
    # 4 contrôleurs : le DQN entraîné, les 2 baselines, ou joueur humain
    parser.add_argument("--controller", choices=["dqn", "greedy", "random", "human"], default="dqn")
    # features basic/rich -> doit matcher les poids chargés
    parser.add_argument("--features", choices=["basic", "rich"], default="basic")
    # chemin custom des poids, sinon on prend le défaut
    parser.add_argument("--weights", type=str, default="")
    # vitesse d'affichage
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    env = SnakeEnv(grid_size=10, feature_set=args.features, seed=args.seed)
    # reset avec seed explicite pour que la démo soit reproductible
    env.reset(seed=args.seed)

    agent = None
    if args.controller == "dqn":
        # si --weights pas fourni, on cherche dans models/dqn_<features>.pt
        weights = Path(args.weights) if args.weights else ROOT / "models" / f"dqn_{args.features}.pt"
        if not weights.exists():
            # message clair pour pas que l'utilisateur cherche 10 min
            raise SystemExit(f"Missing weights: {weights}. Train first with python -m src.train")
        agent = DQNAgent(obs_size=env.obs_size)
        agent.load(weights)

    pygame.init()
    # taille fenêtre : plateau + 28px en bas pour la barre de statut
    size = MARGIN * 2 + env.grid_size * CELL
    screen = pygame.display.set_mode((size, size + 28))
    pygame.display.set_caption("Learning Worlds — Snake DQN")
    font = pygame.font.SysFont("consolas", 16)
    clock = pygame.time.Clock()

    # pending = buffer pour les inputs humains
    # (sinon si on appuie sur une flèche, l'action est consommée 1 seule fois
    #  et le serpent tourne trop vite ; là on garde la dernière action)
    pending, running, done = KEEP, True, False

    while running:
        # gestion des événements pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                # R pour reset la partie sans relancer le programme
                env.reset()
                done, pending = False, KEEP

        if not done:
            # dispatch selon le contrôleur choisi
            if args.controller == "human":
                pending = human_action(pygame.key.get_pressed(), pending)
                # on joue l'action en attente puis on remet pending à KEEP
                # (KEEP = continuer tout droit, valeur neutre)
                action, pending = pending, KEEP
            elif args.controller == "greedy":
                action = greedy_action(env)
            elif args.controller == "random":
                action = random_action(env)
            else:
                # DQN : greedy=True -> pas d'epsilon en démo, on veut voir
                # la politique apprise, pas un comportement aléatoire
                action = agent.act(env._observe(), greedy=True)
            done = env.step(action).done

        draw(screen, env, font, args.controller)
        # limite les FPS, sinon ça tourne à 1000 itérations/s (et le
        # serpent fait 20 pas par seconde sans qu'on comprenne rien)
        clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()