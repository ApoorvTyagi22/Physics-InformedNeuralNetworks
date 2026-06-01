"""
PINN evaluation and validation script.

Loads a trained PINN surrogate and performs detailed validation:

1. L2 relative error against a Jensen wake model reference.
2. Boundary condition satisfaction (inlet, wall, outlet).
3. Velocity and pressure field visualisation.
4. Cross-section profiles at multiple downstream locations.

Usage::

    python src/pinn/evaluate_pinn.py
    python src/pinn/evaluate_pinn.py --config path.yaml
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


def _find_latest_checkpoint(checkpoint_dir: Path, prefix: str) -> str:
    """
    Locate the most recent checkpoint file matching *prefix* in
    *checkpoint_dir*.

    DeepXDE appends a step counter to saved model filenames
    (e.g. ``pinn_ns2d-10000.pt``).  This helper finds the checkpoint
    with the highest step number.

    Args:
        checkpoint_dir: Directory containing ``.pt`` checkpoint files.
        prefix: Filename prefix to match (e.g. ``"pinn_ns2d"``).

    Returns:
        Full path to the checkpoint (without the ``.pt`` extension),
        suitable for passing to ``model.restore``.

    Raises:
        FileNotFoundError: If no matching checkpoints are found.
    """
    candidates = sorted(checkpoint_dir.glob(f"{prefix}-*.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoints matching '{prefix}-*.pt' in {checkpoint_dir}"
        )
    latest = candidates[-1]
    return str(latest).replace(".pt", "")


def evaluate(config: dict) -> dict:
    """
    Run the full evaluation suite on a trained PINN model.

    The function reconstructs the model architecture from the
    configuration, restores the latest checkpoint, and evaluates
    prediction quality on a uniform grid spanning the computational
    domain.

    Args:
        config: Full YAML configuration dictionary.

    Returns:
        A dictionary containing L2 errors, the validation threshold,
        pass/fail status, grid dimensions, and Reynolds number.
    """
    import deepxde as dde
    from src.pinn.navier_stokes import navier_stokes_2d_residual
    from src.farm.layout import create_grid_layout
    from src.farm.wake_model import jensen_wake_deficit
    from src.utils.plotting import (
        plot_velocity_field,
        plot_pressure_field,
    )

    pinn_cfg = config["pinn"]
    farm_cfg = config["farm"]
    val_cfg = config["validation"]["pinn"]
    domain = pinn_cfg["domain"]

    checkpoint_dir = Path(pinn_cfg["checkpoint_dir"])
    model_path = _find_latest_checkpoint(checkpoint_dir, "pinn_ns2d")

    Re = pinn_cfg["reynolds_number"]
    geom = dde.geometry.Rectangle(
        [domain["x_min"], domain["y_min"]],
        [domain["x_max"], domain["y_max"]],
    )
    pde_fn = navier_stokes_2d_residual(Re=Re)
    net_cfg = pinn_cfg["network"]

    def on_inlet(x, on_boundary):
        """Return ``True`` for points on the inlet boundary."""
        return on_boundary and np.isclose(x[0], domain["x_min"])

    bc_dummy = dde.icbc.DirichletBC(
        geom, lambda x: pinn_cfg["inlet_velocity"], on_inlet, component=0
    )
    data = dde.data.PDE(
        geom, pde_fn, [bc_dummy],
        num_domain=100, num_boundary=50, num_test=100,
    )

    layer_sizes = (
        [2]
        + [net_cfg["neurons_per_layer"]] * net_cfg["hidden_layers"]
        + [3]
    )
    net = dde.nn.FNN(
        layer_sizes,
        activation=net_cfg["activation"],
        kernel_initializer="Glorot uniform",
    )
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3)
    model.restore(model_path)

    n_eval = val_cfg.get("num_eval_points", 10000)
    aspect = (domain["x_max"] - domain["x_min"]) / (domain["y_max"] - domain["y_min"])
    nx = int(np.sqrt(n_eval * aspect))
    ny = int(n_eval / nx)

    x_lin = np.linspace(domain["x_min"], domain["x_max"], nx)
    y_lin = np.linspace(domain["y_min"], domain["y_max"], ny)
    X, Y = np.meshgrid(x_lin, y_lin)
    eval_points = np.column_stack([X.ravel(), Y.ravel()])

    predictions = model.predict(eval_points)
    U_pred = predictions[:, 0].reshape(ny, nx)
    V_pred = predictions[:, 1].reshape(ny, nx)
    P_pred = predictions[:, 2].reshape(ny, nx)

    layout = create_grid_layout(farm_cfg)
    norm_pos = layout.normalised_positions()
    inlet_u = pinn_cfg["inlet_velocity"]
    D = farm_cfg["rotor_diameter"]

    U_ref = np.full_like(U_pred, inlet_u)
    V_ref = np.zeros_like(V_pred)

    for tx, ty in norm_pos:
        for i in range(ny):
            for j in range(nx):
                dx = X[i, j] - tx
                dy = abs(Y[i, j] - ty)
                if dx > 0:
                    r_wake = 0.5 + 0.04 * dx
                    if dy < r_wake:
                        deficit = jensen_wake_deficit(dx * D, D, 0.8, 0.04)
                        overlap = max(0, 1 - dy / r_wake)
                        U_ref[i, j] *= (1 - deficit * overlap)

    results_dir = Path("data/results/pinn_evaluation")
    results_dir.mkdir(parents=True, exist_ok=True)

    l2_u = np.sqrt(np.sum((U_pred - U_ref) ** 2)) / np.sqrt(np.sum(U_ref ** 2))
    l2_v = np.sqrt(np.sum(V_pred ** 2)) / max(1e-10, np.sqrt(np.sum(V_ref ** 2 + 1e-10)))
    l2_total = np.sqrt(
        np.sum((U_pred - U_ref) ** 2 + V_pred ** 2)
    ) / np.sqrt(np.sum(U_ref ** 2 + 1e-10))

    logger.info("=" * 60)
    logger.info("VALIDATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"L2 Relative Error (u): {l2_u:.6f}")
    logger.info(f"L2 Relative Error (v): {l2_v:.6f}")
    logger.info(f"L2 Relative Error (total velocity): {l2_total:.6f}")

    threshold = val_cfg["l2_error_threshold"]
    status = "PASS" if l2_total < threshold else "FAIL"
    logger.info(f"L2 threshold: {threshold} -> {status}")

    logger.info(f"\nEvaluation grid: {nx} x {ny} = {nx * ny} points")

    inlet_mask = np.isclose(eval_points[:, 0], domain["x_min"])
    if np.any(inlet_mask):
        inlet_u_pred = predictions[inlet_mask, 0]
        inlet_error = np.abs(inlet_u_pred - inlet_u).mean()
        logger.info(f"\nInlet BC error (u): {inlet_error:.6f}")

    wall_mask = (
        np.isclose(eval_points[:, 1], domain["y_min"])
        | np.isclose(eval_points[:, 1], domain["y_max"])
    )
    if np.any(wall_mask):
        wall_u_error = np.abs(predictions[wall_mask, 0]).mean()
        wall_v_error = np.abs(predictions[wall_mask, 1]).mean()
        logger.info(f"Wall BC error (u): {wall_u_error:.6f}")
        logger.info(f"Wall BC error (v): {wall_v_error:.6f}")

    outlet_mask = np.isclose(eval_points[:, 0], domain["x_max"])
    if np.any(outlet_mask):
        outlet_p_error = np.abs(predictions[outlet_mask, 2]).mean()
        logger.info(f"Outlet BC error (p): {outlet_p_error:.6f}")

    logger.info("\n--- Cross-Section Velocity Profiles ---")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    x_stations = [2.0, 5.0, 8.0, 12.0, 16.0, 19.0]

    for idx, x_station in enumerate(x_stations):
        ax = axes[idx // 3, idx % 3]
        j_idx = np.argmin(np.abs(x_lin - x_station))

        ax.plot(y_lin, U_pred[:, j_idx], "b-", linewidth=2, label="PINN")
        ax.plot(y_lin, U_ref[:, j_idx], "r--", linewidth=2, label="Jensen")
        ax.set_xlabel("y / D")
        ax.set_ylabel("u")
        ax.set_title(f"x/D = {x_station:.1f}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Velocity Cross-Sections: PINN vs Jensen Wake Model", fontsize=14)
    plt.tight_layout()
    plt.savefig(results_dir / "cross_sections.png", dpi=150, bbox_inches="tight")
    logger.info(f"Saved cross-section plots to {results_dir / 'cross_sections.png'}")

    plot_velocity_field(
        X, Y, U_pred, V_pred,
        title="PINN Predicted Velocity",
        save_path=str(results_dir / "velocity_field_pinn.png"),
        turbine_positions=norm_pos,
        show=False,
    )
    plot_velocity_field(
        X, Y, U_ref, V_ref,
        title="Jensen Reference Velocity",
        save_path=str(results_dir / "velocity_field_jensen.png"),
        turbine_positions=norm_pos,
        show=False,
    )

    error_field = np.sqrt((U_pred - U_ref) ** 2 + V_pred ** 2)
    fig, ax = plt.subplots(figsize=(12, 6))
    cf = ax.contourf(X, Y, error_field, levels=50, cmap="hot")
    plt.colorbar(cf, ax=ax, label="Velocity Error")
    ax.scatter(
        norm_pos[:, 0], norm_pos[:, 1],
        marker="^", c="cyan", edgecolors="black", s=100, zorder=5,
    )
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title("Prediction Error: |u_PINN - u_Jensen|")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(results_dir / "error_field.png", dpi=150, bbox_inches="tight")
    plt.close()

    plot_pressure_field(
        X, Y, P_pred,
        title="PINN Predicted Pressure",
        save_path=str(results_dir / "pressure_field.png"),
        show=False,
    )

    report = {
        "l2_error_u": float(l2_u),
        "l2_error_v": float(l2_v),
        "l2_error_total": float(l2_total),
        "l2_threshold": float(threshold),
        "l2_pass": bool(l2_total < threshold),
        "grid_size": f"{nx}x{ny}",
        "reynolds_number": Re,
    }

    with open(results_dir / "validation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"\nValidation report saved to {results_dir / 'validation_report.json'}")
    logger.info("=" * 60)

    return report


def main():
    """Parse command-line arguments and launch evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate PINN surrogate")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    report = evaluate(config)

    if report["l2_pass"]:
        logger.info("\nPINN validation PASSED!")
    else:
        logger.warning("\nPINN validation FAILED — consider more training iterations.")


if __name__ == "__main__":
    main()
