"""
Shared plotting utilities.

Provides consistent visualisation functions for PINN velocity and
pressure fields, wind farm layouts, and MARL training curves.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_velocity_field(
    X: np.ndarray,
    Y: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    title: str = "Velocity Field",
    save_path: str = None,
    turbine_positions: np.ndarray = None,
    show: bool = True,
):
    """
    Create a contour and quiver plot of a 2D velocity field.

    Produces a two-panel figure: the left panel shows a filled contour
    of velocity magnitude, and the right panel overlays a quiver
    (arrow) plot.

    Args:
        X: Meshgrid *x*-coordinates, shape ``(ny, nx)``.
        Y: Meshgrid *y*-coordinates, shape ``(ny, nx)``.
        U: Streamwise velocity component, shape ``(ny, nx)``.
        V: Transverse velocity component, shape ``(ny, nx)``.
        title: Descriptive title prefixed to each sub-plot.
        save_path: If provided, save the figure to this path.
        turbine_positions: Optional ``(N, 2)`` array of normalised
            turbine positions to overlay as markers.
        show: Whether to display the figure interactively.
    """
    speed = np.sqrt(U ** 2 + V ** 2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    cf = ax.contourf(X, Y, speed, levels=50, cmap="RdYlBu_r")
    plt.colorbar(cf, ax=ax, label="Speed |u|")
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(f"{title} — Speed Magnitude")
    ax.set_aspect("equal")

    if turbine_positions is not None:
        ax.scatter(
            turbine_positions[:, 0],
            turbine_positions[:, 1],
            marker="^",
            c="white",
            edgecolors="black",
            s=100,
            zorder=5,
            label="Turbines",
        )
        ax.legend()

    ax = axes[1]
    skip = max(1, len(X) // 20)
    ax.quiver(
        X[::skip, ::skip],
        Y[::skip, ::skip],
        U[::skip, ::skip],
        V[::skip, ::skip],
        speed[::skip, ::skip],
        cmap="RdYlBu_r",
    )
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(f"{title} — Velocity Vectors")
    ax.set_aspect("equal")

    if turbine_positions is not None:
        ax.scatter(
            turbine_positions[:, 0],
            turbine_positions[:, 1],
            marker="^",
            c="white",
            edgecolors="black",
            s=100,
            zorder=5,
        )

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_pressure_field(
    X: np.ndarray,
    Y: np.ndarray,
    P: np.ndarray,
    title: str = "Pressure Field",
    save_path: str = None,
    show: bool = True,
):
    """
    Plot a filled contour of the pressure field.

    Args:
        X: Meshgrid *x*-coordinates, shape ``(ny, nx)``.
        Y: Meshgrid *y*-coordinates, shape ``(ny, nx)``.
        P: Pressure values, shape ``(ny, nx)``.
        title: Plot title.
        save_path: If provided, save the figure to this path.
        show: Whether to display the figure interactively.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    cf = ax.contourf(X, Y, P, levels=50, cmap="coolwarm")
    plt.colorbar(cf, ax=ax, label="Pressure p")
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(title)
    ax.set_aspect("equal")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_training_curves(
    losses: dict,
    title: str = "Training Loss",
    save_path: str = None,
    show: bool = True,
):
    """
    Plot training loss curves on a semi-log scale.

    Args:
        losses: Mapping from loss name to a list of scalar values.
        title: Plot title.
        save_path: If provided, save the figure to this path.
        show: Whether to display the figure interactively.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for name, vals in losses.items():
        ax.semilogy(vals, label=name, linewidth=2)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_farm_layout(
    positions: np.ndarray,
    yaw_angles_deg: np.ndarray = None,
    title: str = "Wind Farm Layout",
    save_path: str = None,
    show: bool = True,
):
    """
    Visualise turbine positions with optional yaw-angle arrows.

    Args:
        positions: Turbine ``(x, y)`` positions, shape ``(N, 2)``.
        yaw_angles_deg: Optional per-turbine yaw angles in degrees.
            When provided, arrows indicate each turbine's yaw
            direction.
        title: Plot title.
        save_path: If provided, save the figure to this path.
        show: Whether to display the figure interactively.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        positions[:, 0], positions[:, 1],
        s=200, c="steelblue", edgecolors="navy", linewidths=2, zorder=5,
    )

    for i, (x, y) in enumerate(positions):
        ax.annotate(
            f"T{i}", (x, y),
            textcoords="offset points", xytext=(10, 10), fontsize=9,
        )

    if yaw_angles_deg is not None:
        arrow_len = (positions.max() - positions.min()) * 0.05
        for i, (x, y) in enumerate(positions):
            angle_rad = np.radians(90 - yaw_angles_deg[i])
            dx = arrow_len * np.cos(angle_rad)
            dy = arrow_len * np.sin(angle_rad)
            ax.arrow(
                x, y, dx, dy,
                head_width=arrow_len * 0.3,
                head_length=arrow_len * 0.2,
                fc="red", ec="red",
            )

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_marl_rewards(
    episode_rewards: list,
    window: int = 20,
    title: str = "MARL Training — Episode Rewards",
    save_path: str = None,
    show: bool = True,
):
    """
    Plot episode rewards with a moving average overlay.

    Args:
        episode_rewards: List of per-episode cumulative rewards.
        window: Width of the moving-average window.
        title: Plot title.
        save_path: If provided, save the figure to this path.
        show: Whether to display the figure interactively.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(episode_rewards, alpha=0.3, color="steelblue", label="Raw")

    if len(episode_rewards) >= window:
        ma = np.convolve(
            episode_rewards, np.ones(window) / window, mode="valid"
        )
        ax.plot(
            range(window - 1, len(episode_rewards)),
            ma, color="navy", linewidth=2, label=f"MA({window})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()
