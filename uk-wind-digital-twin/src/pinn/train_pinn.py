"""
PINN training script.

Trains a Physics-Informed Neural Network using DeepXDE to learn the
velocity and pressure fields around a wind farm layout, regularised
by the 2D steady-state incompressible Navier-Stokes equations.

Usage::

    python src/pinn/train_pinn.py                      # full training
    python src/pinn/train_pinn.py --smoke-test          # quick 500-iter test
    python src/pinn/train_pinn.py --config path.yaml    # custom config
"""

import argparse
import logging
import sys
import os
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


def generate_observation_data(
    config: dict, layout_positions: np.ndarray
) -> tuple:
    """
    Generate synthetic observation data for the data-driven loss term.

    For each turbine location, observation points are placed upstream
    (freestream) and at several downstream stations where the Jensen
    wake model provides approximate velocity deficits.

    Args:
        config: Full YAML configuration dictionary.
        layout_positions: Turbine positions in metres, shape ``(N, 2)``.

    Returns:
        A tuple ``(observe_x, observe_y)`` where *observe_x* has shape
        ``(M, 2)`` (spatial coordinates) and *observe_y* has shape
        ``(M, 3)`` (target *u*, *v*, *p*).
    """
    from src.farm.wake_model import jensen_wake_deficit

    pinn_cfg = config["pinn"]
    inlet_u = pinn_cfg["inlet_velocity"]
    D = config["farm"]["rotor_diameter"]

    norm_pos = layout_positions / D

    points_x = []
    points_y = []

    for tx, ty in norm_pos:
        points_x.append([tx - 1.0, ty])
        points_y.append([inlet_u, 0.0, 0.0])

        for dx in [1.0, 2.0, 3.0, 5.0]:
            deficit = jensen_wake_deficit(dx * D, D, 0.8, 0.04)
            u_wake = inlet_u * (1 - deficit)
            points_x.append([tx + dx, ty])
            points_y.append([u_wake, 0.0, 0.0])

        for dy_off in [-0.3, 0.3]:
            points_x.append([tx + 2.0, ty + dy_off])
            deficit = jensen_wake_deficit(2.0 * D, D, 0.8, 0.04) * 0.5
            points_y.append([inlet_u * (1 - deficit), 0.0, 0.0])

    return np.array(points_x), np.array(points_y)


def train(config: dict, smoke_test: bool = False):
    """
    Build and train the PINN surrogate model.

    Training proceeds in two stages:

    1. **Adam** — fast initial convergence with a fixed learning rate.
    2. **L-BFGS** — fine-tuning with quasi-Newton optimisation
       (skipped during smoke tests).

    Args:
        config: Full YAML configuration dictionary.
        smoke_test: If ``True``, limit training to 500 Adam iterations
            and skip L-BFGS.

    Returns:
        A tuple ``(model, loss_history, train_state)`` from DeepXDE.
    """
    import deepxde as dde
    from src.pinn.navier_stokes import navier_stokes_2d_residual
    from src.farm.layout import create_grid_layout

    pinn_cfg = config["pinn"]
    farm_cfg = config["farm"]

    Re = pinn_cfg["reynolds_number"]
    domain = pinn_cfg["domain"]
    net_cfg = pinn_cfg["network"]
    train_cfg = pinn_cfg["training"]

    geom = dde.geometry.Rectangle(
        [domain["x_min"], domain["y_min"]],
        [domain["x_max"], domain["y_max"]],
    )

    pde_fn = navier_stokes_2d_residual(Re=Re)

    inlet_u = pinn_cfg["inlet_velocity"]

    def on_inlet(x, on_boundary):
        """Return ``True`` for points on the inlet (left) boundary."""
        return on_boundary and np.isclose(x[0], domain["x_min"])

    def on_outlet(x, on_boundary):
        """Return ``True`` for points on the outlet (right) boundary."""
        return on_boundary and np.isclose(x[0], domain["x_max"])

    def on_wall(x, on_boundary):
        """Return ``True`` for points on the top or bottom walls."""
        return on_boundary and (
            np.isclose(x[1], domain["y_min"]) or np.isclose(x[1], domain["y_max"])
        )

    bc_inlet_u = dde.icbc.DirichletBC(
        geom, lambda x: inlet_u, on_inlet, component=0
    )
    bc_inlet_v = dde.icbc.DirichletBC(
        geom, lambda x: 0.0, on_inlet, component=1
    )
    bc_wall_u = dde.icbc.DirichletBC(
        geom, lambda x: 0.0, on_wall, component=0
    )
    bc_wall_v = dde.icbc.DirichletBC(
        geom, lambda x: 0.0, on_wall, component=1
    )
    bc_outlet_p = dde.icbc.DirichletBC(
        geom, lambda x: 0.0, on_outlet, component=2
    )

    bcs = [bc_inlet_u, bc_inlet_v, bc_wall_u, bc_wall_v, bc_outlet_p]

    layout = create_grid_layout(farm_cfg)
    obs_x, obs_y = generate_observation_data(config, layout.positions)

    mask = (
        (obs_x[:, 0] >= domain["x_min"]) & (obs_x[:, 0] <= domain["x_max"])
        & (obs_x[:, 1] >= domain["y_min"]) & (obs_x[:, 1] <= domain["y_max"])
    )
    obs_x = obs_x[mask]
    obs_y = obs_y[mask]

    if len(obs_x) > 0:
        observe_bc = dde.icbc.PointSetBC(obs_x, obs_y[:, 0:1], component=0)
        bcs.append(observe_bc)
        logger.info(f"Added {len(obs_x)} observation points for data-driven loss")

    n_domain = train_cfg["num_domain_points"]
    n_boundary = train_cfg["num_boundary_points"]
    n_test = train_cfg["num_test_points"]

    if smoke_test:
        n_domain = min(n_domain, 500)
        n_boundary = min(n_boundary, 100)
        n_test = min(n_test, 200)

    data = dde.data.PDE(
        geom,
        pde_fn,
        bcs,
        num_domain=n_domain,
        num_boundary=n_boundary,
        num_test=n_test,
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

    n_pde = 3
    n_bc = len(bcs)
    w_physics = train_cfg["weight_physics"]
    w_data = train_cfg["weight_data"]
    loss_weights = [w_physics] * n_pde + [w_data] * n_bc

    model = dde.Model(data, net)

    adam_iters = train_cfg["adam_iterations"]
    if smoke_test:
        adam_iters = 500

    logger.info(f"Stage 1: Adam optimiser for {adam_iters} iterations")
    model.compile(
        "adam",
        lr=train_cfg["adam_lr"],
        loss_weights=loss_weights,
    )
    loss_history, train_state = model.train(
        iterations=adam_iters,
        display_every=max(1, adam_iters // 10),
    )

    if not smoke_test:
        lbfgs_iters = train_cfg["lbfgs_iterations"]
        logger.info(f"Stage 2: L-BFGS optimiser for {lbfgs_iters} iterations")
        model.compile(
            "L-BFGS",
            loss_weights=loss_weights,
        )
        loss_history, train_state = model.train(display_every=500)

    checkpoint_dir = Path(pinn_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(checkpoint_dir / "pinn_ns2d")
    model.save(model_path)
    logger.info(f"Model saved to {model_path}")

    final_losses = train_state.best_loss_test
    logger.info(f"Final test losses: {final_losses}")
    if np.ndim(final_losses) == 0:
        total_loss = float(final_losses)
    else:
        total_loss = float(np.sum(final_losses))
    logger.info(f"Total test loss: {total_loss:.6e}")

    return model, loss_history, train_state


def main():
    """Parse command-line arguments and launch PINN training."""
    parser = argparse.ArgumentParser(description="Train PINN surrogate model")
    parser.add_argument("--config", type=str, default=None, help="Config YAML path")
    parser.add_argument("--smoke-test", action="store_true", help="Quick test run")
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override Adam iterations"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.epochs is not None:
        config["pinn"]["training"]["adam_iterations"] = args.epochs

    model, loss_history, train_state = train(config, smoke_test=args.smoke_test)

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
