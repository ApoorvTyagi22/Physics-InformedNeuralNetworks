"""
Wind farm Gymnasium environment for multi-agent yaw control.

Provides a Gymnasium-compatible environment in which MADDPG agents
learn to set turbine yaw angles that maximise total farm power output
while minimising structural fatigue.

Design decisions:

* **Absolute yaw actions** — each action directly sets the yaw angle
  (mapped from [-1, 1] to [-max_yaw, +max_yaw]) rather than
  accumulating incremental deltas, which prevents drift.
* **Power-ratio reward** — the reward signal is the ratio of achieved
  power to the zero-yaw baseline minus one, giving a clear and bounded
  gradient centred on zero.
* **Stateless wind sampling** — wind conditions are re-sampled every
  step so that each decision is an independent optimisation problem,
  simplifying credit assignment.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.farm.layout import create_grid_layout, WindFarmLayout
from src.farm.wake_model import compute_farm_power


class WindFarmEnv(gym.Env):
    """
    Multi-agent wind farm environment.

    **Observation space** (shared across agents)::

        [wind_speed, wind_direction, yaw_1..N, norm_x_1..N, norm_y_1..N]

    **Action space**::

        [yaw_1, ..., yaw_N]  in [-1, 1]  ->  [-max_yaw, +max_yaw] degrees

    **Reward**::

        power_weight * (power_ratio - 1) - fatigue_weight * CV(turbine_powers)

    Args:
        config: Full YAML configuration dictionary.
        use_pinn: If ``True``, use the PINN surrogate for power
            evaluation instead of the analytical wake model.
        pinn_model: A trained DeepXDE model instance (required when
            *use_pinn* is ``True``).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: dict, use_pinn: bool = False, pinn_model=None):
        super().__init__()

        self.farm_cfg = config["farm"]
        self.marl_cfg = config["marl"]
        self.pinn_cfg = config.get("pinn", {})

        self.layout = create_grid_layout(self.farm_cfg)
        self.n_turbines = self.layout.num_turbines
        self.max_yaw = self.marl_cfg["max_yaw_angle_deg"]

        self.use_pinn = use_pinn
        self.pinn_model = pinn_model

        self.power_weight = self.marl_cfg["reward"]["power_weight"]
        self.fatigue_weight = self.marl_cfg["reward"].get("fatigue_weight", 0.01)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.n_turbines,),
            dtype=np.float32,
        )

        obs_dim = 2 + self.n_turbines + 2 * self.n_turbines
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.wind_speed = 10.0
        self.wind_direction = 270.0
        self.yaw_angles = np.zeros(self.n_turbines, dtype=np.float32)
        self.step_count = 0
        self.max_steps = self.marl_cfg["training"].get("max_steps_per_episode", 50)

        self.norm_positions = self.layout.normalised_positions().astype(np.float32)
        self._baseline_power = None

    def reset(self, seed=None, options=None):
        """
        Reset the environment with randomised wind conditions.

        Args:
            seed: Optional random seed for reproducibility.
            options: Unused; present for Gymnasium API compatibility.

        Returns:
            A tuple ``(observation, info)`` where *info* is an empty
            dictionary.
        """
        super().reset(seed=seed)

        self.wind_speed = self.np_random.uniform(5.0, 20.0)
        self.wind_direction = self.np_random.uniform(0.0, 360.0)
        self.yaw_angles = np.zeros(self.n_turbines, dtype=np.float32)
        self.step_count = 0

        baseline = compute_farm_power(
            self.layout, self.wind_speed, self.wind_direction
        )
        self._baseline_power = baseline["total_power_mw"]

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        """
        Apply yaw angles and compute the reward.

        Actions are clipped to [-1, 1] and linearly mapped to
        [-max_yaw, +max_yaw] degrees.

        Args:
            action: Array of shape ``(n_turbines,)`` with values in
                [-1, 1].

        Returns:
            A Gymnasium five-tuple
            ``(observation, reward, terminated, truncated, info)``.
        """
        self.yaw_angles = (
            np.clip(action, -1.0, 1.0) * self.max_yaw
        ).astype(np.float32)

        self.step_count += 1

        if self.use_pinn and self.pinn_model is not None:
            power_info = self._compute_power_pinn()
        else:
            power_info = compute_farm_power(
                self.layout,
                self.wind_speed,
                self.wind_direction,
                yaw_angles_deg=self.yaw_angles,
            )

        total_power = power_info["total_power_mw"]
        turbine_powers = power_info["turbine_powers_mw"]

        power_ratio = total_power / max(1e-6, self._baseline_power)

        mean_power = np.mean(turbine_powers)
        if mean_power > 1e-6:
            fatigue_cv = np.std(turbine_powers) / mean_power
        else:
            fatigue_cv = 0.0

        reward = (
            self.power_weight * (power_ratio - 1.0)
            - self.fatigue_weight * fatigue_cv
        )

        self.wind_speed = self.np_random.uniform(5.0, 20.0)
        self.wind_direction = self.np_random.uniform(0.0, 360.0)
        baseline = compute_farm_power(
            self.layout, self.wind_speed, self.wind_direction
        )
        self._baseline_power = baseline["total_power_mw"]

        terminated = False
        truncated = self.step_count >= self.max_steps

        info = {
            "total_power_mw": total_power,
            "baseline_power_mw": self._baseline_power,
            "power_gain_pct": (power_ratio - 1.0) * 100,
            "fatigue_penalty": fatigue_cv,
            "yaw_angles": self.yaw_angles.copy(),
            "turbine_powers": turbine_powers,
            "power_ratio": power_ratio,
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """
        Construct the observation vector.

        Returns:
            A flat ``np.float32`` array containing normalised wind
            speed, wind direction, yaw angles, and turbine positions.
        """
        obs = np.concatenate([
            [self.wind_speed / 25.0],
            [self.wind_direction / 360.0],
            self.yaw_angles / self.max_yaw,
            self.norm_positions.flatten() / 20.0,
        ]).astype(np.float32)
        return obs

    def _compute_power_pinn(self) -> dict:
        """
        Compute farm power using the PINN surrogate model.

        Queries the trained PINN at each turbine's normalised position,
        converts the predicted velocity field to effective wind speeds,
        and applies a standard power-curve calculation.

        Returns:
            A dictionary with the same keys as
            :func:`~src.farm.wake_model.compute_farm_power`.
        """
        D = self.farm_cfg["rotor_diameter"]

        query_points = self.layout.normalised_positions()
        predictions = self.pinn_model.predict(query_points)

        u_local = predictions[:, 0]
        v_local = predictions[:, 1]
        effective_speeds = np.sqrt(u_local ** 2 + v_local ** 2)

        inlet_u = self.pinn_cfg.get("inlet_velocity", 1.0)
        effective_speeds = effective_speeds * (self.wind_speed / inlet_u)

        A = np.pi * (D / 2) ** 2
        Cp = 0.45
        rho = 1.225
        yaw_factor = np.cos(np.radians(self.yaw_angles)) ** 3

        turbine_powers_w = 0.5 * rho * A * Cp * effective_speeds ** 3 * yaw_factor
        turbine_powers_mw = turbine_powers_w / 1e6
        rated = self.layout.turbines[0].rated_power_mw
        turbine_powers_mw = np.minimum(turbine_powers_mw, rated)

        return {
            "total_power_mw": float(np.sum(turbine_powers_mw)),
            "turbine_powers_mw": turbine_powers_mw,
            "effective_wind_speeds": effective_speeds,
        }


def make_env(config: dict, **kwargs) -> WindFarmEnv:
    """
    Factory function for creating a :class:`WindFarmEnv`.

    Args:
        config: Full YAML configuration dictionary.
        **kwargs: Additional keyword arguments forwarded to the
            :class:`WindFarmEnv` constructor.

    Returns:
        A configured :class:`WindFarmEnv` instance.
    """
    return WindFarmEnv(config, **kwargs)
