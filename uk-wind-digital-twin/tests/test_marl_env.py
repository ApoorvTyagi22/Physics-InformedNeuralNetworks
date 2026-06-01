"""Tests for the MARL environment and MADDPG components."""

import sys
import pytest
import numpy as np
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def load_test_config():
    """Load the default YAML configuration for testing."""
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


class TestWindFarmEnv:
    """Validate the Gymnasium wind farm environment."""

    def test_env_creation(self):
        """Environment dimensions must match the farm configuration."""
        from src.marl.wind_farm_env import WindFarmEnv

        config = load_test_config()
        env = WindFarmEnv(config)

        assert env.n_turbines == config["farm"]["num_turbines"]
        assert env.action_space.shape[0] == env.n_turbines
        assert env.observation_space.shape[0] > 0

    def test_reset(self):
        """Reset should return a finite observation matching the space."""
        from src.marl.wind_farm_env import WindFarmEnv

        config = load_test_config()
        env = WindFarmEnv(config)
        obs, info = env.reset(seed=42)

        assert obs.shape == env.observation_space.shape
        assert isinstance(info, dict)
        assert np.all(np.isfinite(obs))

    def test_step(self):
        """A single step should return a valid transition tuple."""
        from src.marl.wind_farm_env import WindFarmEnv

        config = load_test_config()
        env = WindFarmEnv(config)
        env.reset(seed=42)

        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, info = env.step(action)

        assert next_obs.shape == env.observation_space.shape
        assert isinstance(reward, float)
        assert np.isfinite(reward)
        assert "total_power_mw" in info
        assert "power_gain_pct" in info
        assert info["total_power_mw"] > 0

    def test_action_clamping(self):
        """Out-of-range actions must be clamped to the yaw bounds."""
        from src.marl.wind_farm_env import WindFarmEnv

        config = load_test_config()
        env = WindFarmEnv(config)
        env.reset(seed=42)

        max_yaw = config["marl"]["max_yaw_angle_deg"]
        action = np.ones(env.n_turbines) * 10.0
        env.step(action)

        assert np.all(np.abs(env.yaw_angles) <= max_yaw + 1e-6)

    def test_episode_truncation(self):
        """The episode must truncate after max_steps_per_episode."""
        from src.marl.wind_farm_env import WindFarmEnv

        config = load_test_config()
        env = WindFarmEnv(config)
        env.reset(seed=42)

        max_steps = config["marl"]["training"]["max_steps_per_episode"]
        for _ in range(max_steps + 5):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            if truncated:
                break

        assert truncated

    def test_reproducibility(self):
        """Identical seeds must produce identical initial observations."""
        from src.marl.wind_farm_env import WindFarmEnv

        config = load_test_config()
        env = WindFarmEnv(config)

        obs1, _ = env.reset(seed=123)
        obs2, _ = env.reset(seed=123)

        np.testing.assert_array_equal(obs1, obs2)


class TestMADDPG:
    """Validate MADDPG network architectures and replay buffer."""

    @pytest.fixture(autouse=True)
    def skip_if_no_torch(self):
        """Skip this test class if PyTorch is not installed."""
        pytest.importorskip("torch")

    def test_actor_output_shape(self):
        """Actor output must have the correct shape and be in [-1, 1]."""
        from src.marl.maddpg import Actor
        import torch

        actor = Actor(obs_dim=10, act_dim=1, hidden_sizes=[64, 64])
        obs = torch.randn(4, 10)
        actions = actor(obs)

        assert actions.shape == (4, 1)
        assert (actions >= -1).all() and (actions <= 1).all()

    def test_critic_output_shape(self):
        """Critic must output a scalar Q-value per batch element."""
        from src.marl.maddpg import Critic
        import torch

        critic = Critic(total_obs_dim=30, total_act_dim=3, hidden_sizes=[128, 128])
        obs = torch.randn(4, 30)
        actions = torch.randn(4, 3)
        q = critic(obs, actions)

        assert q.shape == (4, 1)

    def test_ou_noise_shape(self):
        """OU noise samples must match the requested dimensionality."""
        from src.marl.maddpg import OUNoise

        noise = OUNoise(size=3, sigma=0.2)
        sample = noise.sample()

        assert sample.shape == (3,)

    def test_replay_buffer(self):
        """Buffer sampling must return correctly shaped mini-batches."""
        from src.marl.maddpg import ReplayBuffer

        buf = ReplayBuffer(capacity=100)
        for _ in range(50):
            buf.push(
                np.random.randn(3, 10),
                np.random.randn(3, 1),
                np.random.randn(3),
                np.random.randn(3, 10),
                np.zeros(3),
            )

        assert len(buf) == 50

        obs, actions, rewards, next_obs, dones = buf.sample(16)
        assert obs.shape == (16, 3, 10)
        assert actions.shape == (16, 3, 1)

    def test_maddpg_select_actions(self):
        """MADDPG should produce one action per agent with correct shape."""
        from src.marl.maddpg import MADDPG

        config = load_test_config()["marl"]
        n_agents = 3
        obs_dim = 10
        act_dim = 1

        maddpg = MADDPG(config, obs_dim, act_dim, n_agents)

        obs_list = [
            np.random.randn(obs_dim).astype(np.float32)
            for _ in range(n_agents)
        ]
        actions = maddpg.select_actions(obs_list, explore=True)

        assert actions.shape == (n_agents, act_dim)
