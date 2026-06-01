"""
Multi-Agent Deep Deterministic Policy Gradient (MADDPG).

Implements MADDPG for cooperative wind farm yaw control with:

* **Centralised critic** — observes the joint state-action space of
  all agents during training.
* **Decentralised actors** — each turbine agent selects its yaw angle
  from its own observation at execution time.
* **Ornstein-Uhlenbeck noise** for temporally correlated exploration.
* **Soft (Polyak) target updates** for training stability.

Reference:
    Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I.
    (2017). Multi-Agent Actor-Critic for Mixed Cooperative-Competitive
    Environments. *Advances in Neural Information Processing Systems*, 30.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
from typing import List, Tuple


class Actor(nn.Module):
    """
    Decentralised actor network for a single turbine agent.

    Maps the agent's local observation to a continuous action in [-1, 1]
    via a ``tanh`` output activation.

    Args:
        obs_dim: Dimensionality of the per-agent observation.
        act_dim: Dimensionality of the per-agent action space.
        hidden_sizes: List of hidden-layer widths.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: List[int]):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, act_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Compute the deterministic policy output.

        Args:
            obs: Observation tensor of shape ``(B, obs_dim)``.

        Returns:
            Action tensor of shape ``(B, act_dim)`` in [-1, 1].
        """
        return self.net(obs)


class Critic(nn.Module):
    """
    Centralised critic network.

    Accepts the concatenation of all agents' observations and actions
    and outputs a scalar Q-value estimate.

    Args:
        total_obs_dim: Sum of observation dimensions across all agents.
        total_act_dim: Sum of action dimensions across all agents.
        hidden_sizes: List of hidden-layer widths.
    """

    def __init__(
        self, total_obs_dim: int, total_act_dim: int, hidden_sizes: List[int]
    ):
        super().__init__()
        layers = []
        in_dim = total_obs_dim + total_act_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self, all_obs: torch.Tensor, all_actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Estimate the joint Q-value.

        Args:
            all_obs: Concatenated observations, shape ``(B, total_obs_dim)``.
            all_actions: Concatenated actions, shape ``(B, total_act_dim)``.

        Returns:
            Q-value tensor of shape ``(B, 1)``.
        """
        x = torch.cat([all_obs, all_actions], dim=-1)
        return self.net(x)


class OUNoise:
    """
    Ornstein-Uhlenbeck process for temporally correlated exploration.

    Generates noise that drifts toward zero with characteristic time
    scale ``1/theta``, encouraging sustained directional exploration.

    Args:
        size: Dimensionality of the noise vector.
        mu: Long-run mean of the process.
        theta: Mean-reversion rate.
        sigma: Volatility (standard deviation of the Wiener increments).
    """

    def __init__(
        self,
        size: int,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.2,
    ):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.state = self.mu.copy()

    def reset(self):
        """Reset the process state to the long-run mean."""
        self.state = self.mu.copy()

    def sample(self) -> np.ndarray:
        """
        Draw the next noise sample and advance the internal state.

        Returns:
            Noise vector of shape ``(size,)``.
        """
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(
            len(self.state)
        )
        self.state += dx
        return self.state.copy()


class ReplayBuffer:
    """
    Experience replay buffer for multi-agent transitions.

    Stores ``(obs, actions, rewards, next_obs, dones)`` tuples where
    each element has an agent-first axis.

    Args:
        capacity: Maximum number of transitions to retain.
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ):
        """
        Store a single multi-agent transition.

        Args:
            obs: Observations, shape ``(n_agents, obs_dim)``.
            actions: Actions, shape ``(n_agents, act_dim)``.
            rewards: Scalar rewards, shape ``(n_agents,)``.
            next_obs: Next observations, same shape as *obs*.
            dones: Terminal flags, shape ``(n_agents,)``.
        """
        self.buffer.append((obs, actions, rewards, next_obs, dones))

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a random mini-batch of transitions.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            A tuple of NumPy arrays
            ``(obs, actions, rewards, next_obs, dones)``, each with a
            leading batch dimension.
        """
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            np.array(obs),
            np.array(actions),
            np.array(rewards),
            np.array(next_obs),
            np.array(dones),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class MADDPG:
    """
    Multi-Agent DDPG coordinator.

    Each turbine owns a decentralised :class:`Actor` and shares
    information through a centralised :class:`Critic` during training.

    Args:
        config: ``marl`` section of the YAML configuration.
        obs_dim: Per-agent observation dimensionality.
        act_dim: Per-agent action dimensionality (typically 1 for yaw).
        n_agents: Number of agents (turbines).
    """

    def __init__(self, config: dict, obs_dim: int, act_dim: int, n_agents: int):
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        actor_cfg = config["actor"]
        critic_cfg = config["critic"]
        train_cfg = config["training"]

        self.gamma = train_cfg["gamma"]
        self.tau = train_cfg["tau"]
        self.batch_size = train_cfg["batch_size"]

        total_obs = obs_dim * n_agents
        total_act = act_dim * n_agents

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actors = []
        self.target_actors = []
        self.actor_optimizers = []
        self.critics = []
        self.target_critics = []
        self.critic_optimizers = []
        self.noises = []

        for _ in range(n_agents):
            actor = Actor(obs_dim, act_dim, actor_cfg["hidden_sizes"]).to(self.device)
            target_actor = Actor(obs_dim, act_dim, actor_cfg["hidden_sizes"]).to(
                self.device
            )
            target_actor.load_state_dict(actor.state_dict())

            critic = Critic(total_obs, total_act, critic_cfg["hidden_sizes"]).to(
                self.device
            )
            target_critic = Critic(total_obs, total_act, critic_cfg["hidden_sizes"]).to(
                self.device
            )
            target_critic.load_state_dict(critic.state_dict())

            self.actors.append(actor)
            self.target_actors.append(target_actor)
            self.actor_optimizers.append(
                torch.optim.Adam(actor.parameters(), lr=actor_cfg["lr"])
            )
            self.critics.append(critic)
            self.target_critics.append(target_critic)
            self.critic_optimizers.append(
                torch.optim.Adam(critic.parameters(), lr=critic_cfg["lr"])
            )
            self.noises.append(
                OUNoise(act_dim, sigma=train_cfg.get("noise_sigma", 0.2))
            )

        self.buffer = ReplayBuffer(train_cfg["buffer_size"])

    def select_actions(
        self, obs_list: List[np.ndarray], explore: bool = True
    ) -> np.ndarray:
        """
        Select actions for all agents.

        Args:
            obs_list: List of per-agent observation vectors.
            explore: Whether to add Ornstein-Uhlenbeck exploration noise.

        Returns:
            An ``(n_agents, act_dim)`` array of actions in [-1, 1].
        """
        actions = []
        for i, obs in enumerate(obs_list):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                action = self.actors[i](obs_t).cpu().numpy().flatten()

            if explore:
                action += self.noises[i].sample()[: self.act_dim]
                action = np.clip(action, -1.0, 1.0)

            actions.append(action)

        return np.array(actions)

    def update(self) -> dict:
        """
        Perform one gradient step for all agents' actors and critics.

        Returns:
            A dictionary with mean ``"critic_loss"`` and
            ``"actor_loss"`` across agents, or an empty dict if the
            buffer contains fewer samples than the batch size.
        """
        if len(self.buffer) < self.batch_size:
            return {}

        obs_batch, act_batch, rew_batch, next_obs_batch, done_batch = (
            self.buffer.sample(self.batch_size)
        )

        obs_t = torch.FloatTensor(obs_batch).to(self.device)
        act_t = torch.FloatTensor(act_batch).to(self.device)
        rew_t = torch.FloatTensor(rew_batch).to(self.device)
        next_obs_t = torch.FloatTensor(next_obs_batch).to(self.device)
        done_t = torch.FloatTensor(done_batch).to(self.device)

        losses = {"critic": [], "actor": []}

        for agent_idx in range(self.n_agents):
            target_actions = []
            for j in range(self.n_agents):
                next_obs_j = next_obs_t[:, j]
                target_actions.append(self.target_actors[j](next_obs_j))
            target_actions_cat = torch.cat(target_actions, dim=-1)
            next_obs_cat = next_obs_t.reshape(self.batch_size, -1)

            target_q = self.target_critics[agent_idx](
                next_obs_cat, target_actions_cat
            ).squeeze()

            reward_i = rew_t[:, agent_idx]
            done_i = done_t[:, agent_idx]
            y = reward_i + self.gamma * (1 - done_i) * target_q

            obs_cat = obs_t.reshape(self.batch_size, -1)
            act_cat = act_t.reshape(self.batch_size, -1)
            q = self.critics[agent_idx](obs_cat, act_cat).squeeze()

            critic_loss = F.mse_loss(q, y.detach())
            self.critic_optimizers[agent_idx].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.critics[agent_idx].parameters(), 0.5
            )
            self.critic_optimizers[agent_idx].step()
            losses["critic"].append(critic_loss.item())

            curr_actions = []
            for j in range(self.n_agents):
                if j == agent_idx:
                    curr_actions.append(self.actors[j](obs_t[:, j]))
                else:
                    curr_actions.append(act_t[:, j])
            curr_actions_cat = torch.cat(curr_actions, dim=-1)

            actor_loss = -self.critics[agent_idx](
                obs_cat, curr_actions_cat
            ).mean()
            self.actor_optimizers[agent_idx].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.actors[agent_idx].parameters(), 0.5
            )
            self.actor_optimizers[agent_idx].step()
            losses["actor"].append(actor_loss.item())

        self._soft_update()

        return {
            "critic_loss": np.mean(losses["critic"]),
            "actor_loss": np.mean(losses["actor"]),
        }

    def _soft_update(self):
        """Apply Polyak averaging to all target networks."""
        for i in range(self.n_agents):
            for target_param, param in zip(
                self.target_actors[i].parameters(),
                self.actors[i].parameters(),
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
            for target_param, param in zip(
                self.target_critics[i].parameters(),
                self.critics[i].parameters(),
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )

    def reset_noise(self):
        """Reset the Ornstein-Uhlenbeck noise process for all agents."""
        for noise in self.noises:
            noise.reset()

    def save(self, path: str):
        """
        Save all network parameters to a checkpoint file.

        Args:
            path: Destination file path.
        """
        checkpoint = {
            "actors": [a.state_dict() for a in self.actors],
            "critics": [c.state_dict() for c in self.critics],
            "target_actors": [a.state_dict() for a in self.target_actors],
            "target_critics": [c.state_dict() for c in self.target_critics],
        }
        torch.save(checkpoint, path)

    def load(self, path: str):
        """
        Load network parameters from a checkpoint file.

        Args:
            path: Source file path.
        """
        checkpoint = torch.load(path, map_location=self.device)
        for i in range(self.n_agents):
            self.actors[i].load_state_dict(checkpoint["actors"][i])
            self.critics[i].load_state_dict(checkpoint["critics"][i])
            self.target_actors[i].load_state_dict(checkpoint["target_actors"][i])
            self.target_critics[i].load_state_dict(checkpoint["target_critics"][i])
