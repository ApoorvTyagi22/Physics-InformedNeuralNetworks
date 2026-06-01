"""
MARL training script.

Trains MADDPG agents to optimise wind farm yaw angles for maximum
power output with minimum structural fatigue.

Usage::

    python src/marl/train_marl.py                      # full training
    python src/marl/train_marl.py --smoke-test          # quick 10-episode test
    python src/marl/train_marl.py --config path.yaml    # custom config
"""

import argparse
import logging
import sys
import json
import numpy as np
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> dict:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to the YAML file.  Defaults to
            ``configs/default.yaml`` relative to the project root.

    Returns:
        Parsed configuration dictionary.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def train(config: dict, smoke_test: bool = False) -> dict:
    """
    Train MADDPG agents on the wind farm environment.

    After training, the function runs an evaluation loop comparing the
    learned policy against a greedy zero-yaw baseline.

    Args:
        config: Full YAML configuration dictionary.
        smoke_test: If ``True``, limit training to 10 episodes and
            reduce the evaluation set.

    Returns:
        A results dictionary containing training curves, best reward,
        best yaw configuration, and evaluation statistics.
    """
    from src.marl.wind_farm_env import WindFarmEnv
    from src.marl.maddpg import MADDPG

    marl_cfg = config["marl"]
    train_cfg = marl_cfg["training"]

    env = WindFarmEnv(config)
    n_agents = env.n_turbines

    obs_dim = env.observation_space.shape[0]
    act_dim = 1

    logger.info(
        f"Environment: {n_agents} turbines, obs_dim={obs_dim}, act_dim={act_dim}"
    )

    maddpg = MADDPG(marl_cfg, obs_dim, act_dim, n_agents)

    episodes = train_cfg["episodes"]
    max_steps = train_cfg["max_steps_per_episode"]

    if smoke_test:
        episodes = 10
        max_steps = min(max_steps, 20)

    episode_rewards = []
    episode_power_gains = []
    best_reward = -np.inf
    best_yaw_config = None

    checkpoint_dir = Path(marl_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting training: {episodes} episodes, {max_steps} steps/ep")
    logger.info(f"Device: {maddpg.device}")

    for ep in range(episodes):
        obs, _ = env.reset()
        maddpg.reset_noise()

        ep_reward = 0
        ep_power_gains = []

        for step in range(max_steps):
            obs_list = [obs] * n_agents
            actions = maddpg.select_actions(obs_list, explore=True)

            flat_action = actions.flatten()
            next_obs, reward, terminated, truncated, info = env.step(flat_action)

            ep_reward += reward
            ep_power_gains.append(info["power_gain_pct"])

            obs_multi = np.stack([obs] * n_agents)
            next_obs_multi = np.stack([next_obs] * n_agents)
            rewards_multi = np.full(n_agents, reward)
            dones_multi = np.full(n_agents, float(terminated))

            maddpg.buffer.push(
                obs_multi, actions, rewards_multi, next_obs_multi, dones_multi
            )

            maddpg.update()

            obs = next_obs

            if terminated or truncated:
                break

        ep_mean_gain = np.mean(ep_power_gains)
        episode_rewards.append(ep_reward)
        episode_power_gains.append(ep_mean_gain)

        if ep_reward > best_reward:
            best_reward = ep_reward
            best_yaw_config = info["yaw_angles"].copy()
            maddpg.save(str(checkpoint_dir / "best_model.pt"))

        if (ep + 1) % max(1, episodes // 20) == 0 or ep == 0:
            recent_rewards = episode_rewards[-20:]
            mean_reward = np.mean(recent_rewards)
            logger.info(
                f"Episode {ep + 1}/{episodes} | "
                f"Reward: {ep_reward:.4f} | "
                f"Mean(20): {mean_reward:.4f} | "
                f"Power Gain: {ep_mean_gain:.2f}% | "
                f"Best: {best_reward:.4f}"
            )

    maddpg.save(str(checkpoint_dir / "final_model.pt"))

    results = {
        "episodes": episodes,
        "final_mean_reward": float(np.mean(episode_rewards[-20:])),
        "best_reward": float(best_reward),
        "best_yaw_config": (
            best_yaw_config.tolist() if best_yaw_config is not None else None
        ),
        "mean_power_gain_pct": float(np.mean(episode_power_gains[-20:])),
        "all_episode_rewards": [float(r) for r in episode_rewards],
    }

    results_path = checkpoint_dir / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    try:
        from src.utils.plotting import plot_marl_rewards
        plot_marl_rewards(
            episode_rewards,
            title="MADDPG Training - Episode Rewards",
            save_path=str(checkpoint_dir / "training_rewards.png"),
            show=False,
        )
    except Exception as e:
        logger.warning(f"Could not generate plots: {e}")

    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION: Optimised vs Greedy Baseline")
    logger.info("=" * 60)

    n_eval = 50 if not smoke_test else 5
    greedy_powers = []
    optimised_powers = []

    for _ in range(n_eval):
        obs, _ = env.reset()

        greedy_result = env._baseline_power
        greedy_powers.append(greedy_result)

        total_power_optimised = greedy_result
        for step in range(max_steps):
            obs_list = [obs] * n_agents
            actions = maddpg.select_actions(obs_list, explore=False)
            flat_action = actions.flatten()
            obs, reward, terminated, truncated, info = env.step(flat_action)
            total_power_optimised = info["total_power_mw"]
            if terminated or truncated:
                break

        optimised_powers.append(total_power_optimised)

    mean_greedy = np.mean(greedy_powers)
    mean_optimised = np.mean(optimised_powers)
    improvement = (mean_optimised - mean_greedy) / max(1e-6, mean_greedy) * 100

    logger.info(f"Greedy baseline: {mean_greedy:.2f} MW (mean)")
    logger.info(f"MADDPG optimised: {mean_optimised:.2f} MW (mean)")
    logger.info(f"Improvement: {improvement:.2f}%")

    threshold = config["validation"]["marl"]["min_power_improvement_pct"]
    status = "PASS" if improvement >= threshold else "FAIL"
    logger.info(f"Threshold ({threshold}%): {status}")

    results["eval_greedy_mw"] = float(mean_greedy)
    results["eval_optimised_mw"] = float(mean_optimised)
    results["eval_improvement_pct"] = float(improvement)
    results["eval_pass"] = bool(improvement >= threshold)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


def main():
    """Parse command-line arguments and launch MARL training."""
    parser = argparse.ArgumentParser(description="Train MADDPG for wind farm")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.episodes is not None:
        config["marl"]["training"]["episodes"] = args.episodes

    results = train(config, smoke_test=args.smoke_test)

    if results.get("eval_pass", False):
        logger.info("\nMARL training & evaluation PASSED!")
    else:
        logger.info("\nMARL needs more training episodes or tuning.")


if __name__ == "__main__":
    main()
