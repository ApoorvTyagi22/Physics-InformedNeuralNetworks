"""
PINN-based yaw angle optimiser.

Uses the Jensen wake model (or, optionally, a trained PINN surrogate) as
a fast evaluator and runs classical optimisation to find the yaw angles
that maximise total farm power output.

Strategy:

1. Define the objective as the negative total farm power.
2. Minimise with ``scipy.optimize.minimize`` (L-BFGS-B, multi-start)
   or ``differential_evolution`` for a global search.
3. Compare the optimised result against a greedy zero-yaw baseline.
4. Sweep across a grid of wind speed / direction scenarios.

Usage::

    python src/pinn/optimize_yaw.py
    python src/pinn/optimize_yaw.py --config configs/m3_scaled.yaml
"""

import argparse
import logging
import sys
import json
import numpy as np
import yaml
from pathlib import Path
from scipy.optimize import minimize, differential_evolution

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


def optimize_yaw_angles(
    layout,
    wind_speed: float,
    wind_direction_deg: float,
    max_yaw_deg: float = 30.0,
    method: str = "lbfgsb",
    n_restarts: int = 5,
) -> dict:
    """
    Find optimal yaw angles for a single wind condition.

    Args:
        layout: :class:`WindFarmLayout` instance.
        wind_speed: Free-stream wind speed in m/s.
        wind_direction_deg: Incoming wind direction in degrees.
        max_yaw_deg: Maximum allowable yaw deflection per turbine.
        method: ``"lbfgsb"`` for multi-start L-BFGS-B or ``"de"``
            for differential evolution.
        n_restarts: Number of random restarts when using L-BFGS-B.

    Returns:
        A dictionary containing the baseline and optimised power (MW),
        the absolute and percentage power gain, optimal yaw angles,
        and per-turbine power / wind-speed breakdowns.
    """
    from src.farm.wake_model import compute_farm_power

    n = layout.num_turbines

    baseline = compute_farm_power(layout, wind_speed, wind_direction_deg)
    baseline_power = baseline["total_power_mw"]

    def objective(yaw_angles_deg):
        """Negative total power (minimisation target)."""
        result = compute_farm_power(
            layout, wind_speed, wind_direction_deg,
            yaw_angles_deg=yaw_angles_deg,
        )
        return -result["total_power_mw"]

    bounds = [(-max_yaw_deg, max_yaw_deg)] * n

    best_result = None
    best_power = baseline_power

    if method == "de":
        result = differential_evolution(
            objective, bounds, seed=42,
            maxiter=200, tol=1e-6, polish=True,
        )
        opt_yaw = result.x
        opt_power = -result.fun
    else:
        for restart in range(n_restarts):
            if restart == 0:
                x0 = np.zeros(n)
            else:
                np.random.seed(restart)
                x0 = np.random.uniform(-max_yaw_deg * 0.5, max_yaw_deg * 0.5, n)

            result = minimize(
                objective, x0, method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 500, "ftol": 1e-10},
            )
            power = -result.fun
            if power > best_power:
                best_power = power
                best_result = result

        if best_result is not None:
            opt_yaw = best_result.x
            opt_power = best_power
        else:
            opt_yaw = np.zeros(n)
            opt_power = baseline_power

    opt_result = compute_farm_power(
        layout, wind_speed, wind_direction_deg,
        yaw_angles_deg=opt_yaw,
    )

    power_gain_mw = opt_power - baseline_power
    power_gain_pct = power_gain_mw / max(1e-6, baseline_power) * 100

    return {
        "wind_speed_ms": wind_speed,
        "wind_direction_deg": wind_direction_deg,
        "baseline_power_mw": baseline_power,
        "optimised_power_mw": opt_power,
        "power_gain_mw": power_gain_mw,
        "power_gain_pct": power_gain_pct,
        "optimal_yaw_angles_deg": opt_yaw.tolist(),
        "baseline_turbine_powers": baseline["turbine_powers_mw"].tolist(),
        "optimised_turbine_powers": opt_result["turbine_powers_mw"].tolist(),
        "baseline_wind_speeds": baseline["effective_wind_speeds"].tolist(),
        "optimised_wind_speeds": opt_result["effective_wind_speeds"].tolist(),
    }


def run_optimization_sweep(config: dict) -> dict:
    """
    Run yaw optimisation across a grid of wind conditions.

    Tests multiple wind speeds and directions to build a yaw-angle
    lookup table for the digital twin.

    Args:
        config: Full YAML configuration dictionary.

    Returns:
        A report dictionary with per-scenario results and aggregate
        statistics.
    """
    from src.farm.layout import create_grid_layout

    farm_cfg = config["farm"]
    marl_cfg = config["marl"]
    max_yaw = marl_cfg["max_yaw_angle_deg"]

    layout = create_grid_layout(farm_cfg)
    logger.info(f"Farm: {layout.num_turbines} turbines, {layout.name}")

    wind_speeds = [7.0, 10.0, 13.0, 16.0]
    wind_directions = [0, 45, 90, 135, 180, 225, 270, 315]

    results = []
    total_baseline = 0.0
    total_optimised = 0.0

    logger.info(f"\n{'=' * 80}")
    logger.info("YAW ANGLE OPTIMIZATION SWEEP")
    logger.info(f"{'=' * 80}")
    logger.info(
        f"{'Wind Speed':>12} {'Direction':>10} {'Baseline MW':>12} "
        f"{'Optimised MW':>13} {'Gain':>8} {'Best Yaw (first 4)':>30}"
    )
    logger.info(f"{'-' * 80}")

    for ws in wind_speeds:
        for wd in wind_directions:
            r = optimize_yaw_angles(
                layout, ws, wd,
                max_yaw_deg=max_yaw,
                method="lbfgsb",
                n_restarts=5,
            )
            results.append(r)
            total_baseline += r["baseline_power_mw"]
            total_optimised += r["optimised_power_mw"]

            yaw_preview = [f"{y:+.1f}" for y in r["optimal_yaw_angles_deg"][:4]]
            logger.info(
                f"{ws:>10.1f} m/s {wd:>8.0f} deg {r['baseline_power_mw']:>12.3f} "
                f"{r['optimised_power_mw']:>13.3f} {r['power_gain_pct']:>+7.2f}% "
                f"{str(yaw_preview):>30}"
            )

    overall_gain = (total_optimised - total_baseline) / total_baseline * 100
    positive_scenarios = sum(1 for r in results if r["power_gain_pct"] > 0.1)

    logger.info(f"{'-' * 80}")
    logger.info("SUMMARY")
    logger.info(f"  Total baseline:  {total_baseline:.3f} MW")
    logger.info(f"  Total optimised: {total_optimised:.3f} MW")
    logger.info(f"  Overall gain:    {overall_gain:+.2f}%")
    logger.info(f"  Scenarios with gain > 0.1%: {positive_scenarios}/{len(results)}")
    logger.info(
        f"  Best single scenario gain:  "
        f"{max(r['power_gain_pct'] for r in results):+.2f}%"
    )
    logger.info(f"{'=' * 80}")

    results_dir = Path("data/results/yaw_optimization")
    results_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "farm": farm_cfg,
        "max_yaw_deg": max_yaw,
        "overall_gain_pct": overall_gain,
        "positive_scenarios": positive_scenarios,
        "total_scenarios": len(results),
        "scenarios": results,
    }
    with open(results_dir / "optimization_results.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"\nResults saved to {results_dir / 'optimization_results.json'}")

    _plot_results(results, layout, results_dir)

    return report


def _plot_results(results: list, layout, results_dir: Path):
    """
    Generate visualisations for the optimisation sweep.

    Produces three figures:

    * **Power-gain heatmap** — gain (%) vs wind speed and direction.
    * **Best-scenario detail** — per-turbine power comparison, optimal
      yaw angles, and effective wind speeds.
    * **Polar plot** — gain (%) by wind direction for each wind speed.

    Args:
        results: List of per-scenario result dictionaries.
        layout: :class:`WindFarmLayout` used in the sweep.
        results_dir: Directory in which to save the plots.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    speeds = sorted(set(r["wind_speed_ms"] for r in results))
    dirs = sorted(set(r["wind_direction_deg"] for r in results))

    gain_matrix = np.zeros((len(speeds), len(dirs)))
    for r in results:
        i = speeds.index(r["wind_speed_ms"])
        j = dirs.index(r["wind_direction_deg"])
        gain_matrix[i, j] = r["power_gain_pct"]

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(
        gain_matrix, cmap="RdYlGn", aspect="auto",
        vmin=min(0, gain_matrix.min()), vmax=max(gain_matrix.max(), 1),
    )
    ax.set_xticks(range(len(dirs)))
    ax.set_xticklabels([f"{d} deg" for d in dirs])
    ax.set_yticks(range(len(speeds)))
    ax.set_yticklabels([f"{s} m/s" for s in speeds])
    ax.set_xlabel("Wind Direction")
    ax.set_ylabel("Wind Speed")
    ax.set_title("Power Gain from Yaw Optimization (%)")
    plt.colorbar(im, ax=ax, label="Power Gain (%)")

    for i in range(len(speeds)):
        for j in range(len(dirs)):
            ax.text(
                j, i, f"{gain_matrix[i, j]:+.1f}%",
                ha="center", va="center", fontsize=9,
                color="black" if abs(gain_matrix[i, j]) < 2 else "white",
            )

    plt.tight_layout()
    plt.savefig(results_dir / "power_gain_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved heatmap to {results_dir / 'power_gain_heatmap.png'}")

    best = max(results, key=lambda r: r["power_gain_pct"])
    n = len(best["optimal_yaw_angles_deg"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    x_idx = np.arange(n)
    width = 0.35

    ax = axes[0]
    ax.bar(
        x_idx - width / 2, best["baseline_turbine_powers"], width,
        label="Baseline (yaw=0)", color="steelblue", alpha=0.8,
    )
    ax.bar(
        x_idx + width / 2, best["optimised_turbine_powers"], width,
        label="Optimised", color="seagreen", alpha=0.8,
    )
    ax.set_xlabel("Turbine ID")
    ax.set_ylabel("Power (MW)")
    ax.set_title(
        f"Best Scenario: {best['wind_speed_ms']} m/s, "
        f"{best['wind_direction_deg']} deg\n"
        f"Gain: {best['power_gain_pct']:+.2f}%"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    colors = ["seagreen" if y > 0 else "coral" for y in best["optimal_yaw_angles_deg"]]
    ax.bar(x_idx, best["optimal_yaw_angles_deg"], color=colors, alpha=0.8)
    ax.set_xlabel("Turbine ID")
    ax.set_ylabel("Yaw Angle (deg)")
    ax.set_title("Optimal Yaw Angles")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    ax.bar(
        x_idx - width / 2, best["baseline_wind_speeds"], width,
        label="Baseline", color="steelblue", alpha=0.8,
    )
    ax.bar(
        x_idx + width / 2, best["optimised_wind_speeds"], width,
        label="Optimised", color="seagreen", alpha=0.8,
    )
    ax.set_xlabel("Turbine ID")
    ax.set_ylabel("Effective Wind Speed (m/s)")
    ax.set_title("Wind Speed at Each Turbine")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "best_scenario_detail.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved best scenario plot to {results_dir / 'best_scenario_detail.png'}")

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection="polar"))
    for ws in sorted(set(r["wind_speed_ms"] for r in results)):
        gains = []
        dirs_rad = []
        for r in results:
            if r["wind_speed_ms"] == ws:
                dirs_rad.append(np.radians(r["wind_direction_deg"]))
                gains.append(max(0, r["power_gain_pct"]))
        dirs_rad.append(dirs_rad[0])
        gains.append(gains[0])
        ax.plot(dirs_rad, gains, "o-", linewidth=2, label=f"{ws} m/s")

    ax.set_title("Power Gain by Wind Direction (%)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(
        results_dir / "polar_gain_by_direction.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    logger.info(f"Saved polar plot to {results_dir / 'polar_gain_by_direction.png'}")


def main():
    """Parse command-line arguments and launch the optimisation sweep."""
    parser = argparse.ArgumentParser(description="PINN-based yaw optimization")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    report = run_optimization_sweep(config)

    logger.info(
        f"\nOptimization complete! Overall gain: {report['overall_gain_pct']:+.2f}%"
    )


if __name__ == "__main__":
    main()
