"""DQN agent with experience replay and a target network."""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Tuple

import numpy as np
import torch
from torch import nn, optim


class QNet(nn.Module):
    def __init__(self, obs_size: int, action_size: int, hidden: int = 128) -> None:
        super().__init__()
        # MLP simple : l'obs est un vecteur, pas une image donc pas besoin
        # de conv. J'ai testé 64 en hidden -> résultats quasi identiques,
        # 128 c'est un bon compromis vitesse/perf.
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Transition:
    # une transition (s, a, r, s', done) stockée dans le buffer
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000) -> None:
        # deque avec maxlen = ring buffer automatique : quand c'est plein,
        # les vieilles transitions sont écrasées sans qu'on ait rien à faire
        self.memory: Deque[Transition] = deque(maxlen=capacity)

    def push(self, *args) -> None:
        # *args pour pas avoir à répéter les 5 params à chaque appel
        self.memory.append(Transition(*args))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        # échantillonnage uniforme (pas de prioritized replay, trop galère
        # pour un gain marginal sur ce projet)
        idx = np.random.choice(len(self.memory), batch_size, replace=False)
        batch = [self.memory[i] for i in idx]
        states = torch.tensor(np.stack([t.state for t in batch]), dtype=torch.float32)
        actions = torch.tensor([t.action for t in batch], dtype=torch.int64)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        next_states = torch.tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32)
        # done en float32 pour pouvoir faire (1 - dones) * gamma * next_q
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.memory)


class DQNAgent:
    def __init__(
        self,
        obs_size: int,
        action_size: int = 3,
        hidden: int = 128,
        gamma: float = 0.9,
        lr: float = 1e-3,
        batch_size: int = 64,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.02,
        epsilon_decay: int = 8_000,
        target_sync: int = 250,
        device: Optional[str] = None,
    ) -> None:
        self.obs_size = obs_size
        self.action_size = action_size
        # gamma=0.9 c'est court, mais sur Snake les récompenses sont
        # assez denses (reward shaping +/-0.1) donc ça suffit
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_sync = target_sync
        # GPU si dispo, sinon CPU (de toute façon le réseau est minuscule)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.policy = QNet(obs_size, action_size, hidden).to(self.device)
        # target network : copie du policy, mais figée (mise à jour périodique)
        # c'est ça qui stabilise le DQN (Mnih et al.)
        self.target = QNet(obs_size, action_size, hidden).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        # compteurs : steps_done pour epsilon, learn_steps pour la synchro target
        self.steps_done = 0
        self.learn_steps = 0

    @property
    def epsilon(self) -> float:
        # décroissance LINÉAIRE de epsilon (pas exponentielle, plus simple
        # à raisonner pour l'analyse)
        t = min(1.0, self.steps_done / self.epsilon_decay)
        return self.epsilon_start + t * (self.epsilon_end - self.epsilon_start)

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        # epsilon-greedy : avec proba epsilon on joue aléatoire
        if not greedy and np.random.rand() < self.epsilon:
            return int(np.random.randint(self.action_size))
        # sinon on prend l'argmax des Q-values
        with torch.no_grad():
            # unsqueeze(0) pour avoir un batch de taille 1
            x = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.policy(x).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done) -> None:
        # push dans le buffer + incrémente steps_done (pour epsilon)
        self.buffer.push(state, action, reward, next_state, done)
        self.steps_done += 1

    def learn(self) -> float | None:
        # pas assez de données pour un batch -> on skip ce step
        if len(self.buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        # tout sur le bon device (GPU/CPU)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Q(s, a) pour l'action qu'on a RÉELLEMENT prise
        # gather(1, actions.unsqueeze(1)) : sélectionne la Q-value correspondante
        q_values = self.policy(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # cible DQN classique : max sur les actions du target network
            # (pas de Double DQN ici, on reste sur la version Vanilla)
            next_q = self.target(next_states).max(dim=1).values
            # (1 - dones) : si l'état est terminal, on n'ajoute pas gamma * next_q
            target_q = rewards + (1.0 - dones) * self.gamma * next_q
        loss = nn.functional.mse_loss(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # gradient clipping : sans ça, ça divergeait sur certains seeds
        # (Q-values qui explosent après ~150 épisodes)
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_sync == 0:
            # copie policy -> target tous les 250 learn_steps
            self.target.load_state_dict(self.policy.state_dict())
        return float(loss.item())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        # crée le dossier parent si besoin (models/ par ex.)
        path.parent.mkdir(parents=True, exist_ok=True)
        # on sauvegarde TOUT : pas juste les poids, mais aussi les compteurs
        # et l'optimizer (pour pouvoir reprendre un entraînement si besoin)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "obs_size": self.obs_size,
                "action_size": self.action_size,
                "steps_done": self.steps_done,
                "learn_steps": self.learn_steps,
                "optimizer": self.optimizer.state_dict(),
                "config": {
                    "gamma": self.gamma,
                    "batch_size": self.batch_size,
                    "epsilon_start": self.epsilon_start,
                    "epsilon_end": self.epsilon_end,
                    "epsilon_decay": self.epsilon_decay,
                    "target_sync": self.target_sync,
                },
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        try:
            # weights_only=False parce que je stocke aussi l'optimizer state
            # (pas juste des tensors, donc le mode "sécurisé" par défaut de
            # torch récent bloquerait)
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            # compat avec les vieilles versions de torch qui n'ont pas ce kwarg
            ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        # on recopie aussi dans le target (sinon il reste aléatoire)
        self.target.load_state_dict(ckpt["policy"])
        # on récupère les compteurs pour reprendre où on en était
        self.steps_done = int(ckpt.get("steps_done", 0))
        self.learn_steps = int(ckpt.get("learn_steps", 0))
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        # eval mode : désactive dropout/batchnorm (y'en a pas ici mais
        # c'est la bonne pratique pour l'inférence)
        self.policy.eval()
        self.target.eval()