"""
Data preprocessing pipeline.

Merges ESO wind generation data with UKPN grid constraints and derives
boundary condition parameters for the PINN surrogate model.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


def preprocess(config: dict, eso_df: pd.DataFrame, ukpn_df: pd.DataFrame) -> dict:
    """
    Merge and preprocess ESO and UKPN data into PINN-ready formats.

    The function joins the two DataFrames on timestamp, computes
    summary statistics that inform PINN boundary conditions, and
    samples a set of representative wind scenarios for training.

    Args:
        config: Full YAML configuration dictionary.
        eso_df: ESO wind generation DataFrame (see
            :func:`~src.data.eso_fetcher.fetch_eso_data`).
        ukpn_df: UKPN grid constraint DataFrame (see
            :func:`~src.data.ukpn_fetcher.fetch_ukpn_data`).

    Returns:
        A dictionary with keys:

        - ``"merged_df"`` — the combined DataFrame.
        - ``"boundary_conditions"`` — derived PINN boundary parameters.
        - ``"wind_scenarios"`` — an ``(N, 2)`` array of
          ``(wind_speed, wind_direction)`` samples.
    """
    processed_dir = Path(config["data"].get("processed_dir", "data/processed"))
    processed_dir.mkdir(parents=True, exist_ok=True)

    eso_df["timestamp"] = pd.to_datetime(eso_df["timestamp"])
    ukpn_df["timestamp"] = pd.to_datetime(ukpn_df["timestamp"])

    merged = pd.merge(eso_df, ukpn_df, on="timestamp", how="inner")
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    logger.info(f"Merged dataset: {len(merged)} rows")

    wind_speeds = merged["wind_speed_ms"].values
    mean_wind = np.mean(wind_speeds)
    std_wind = np.std(wind_speeds)

    capacity_factor = (
        merged["wind_generation_mw"].mean() / merged["capacity_mw"].iloc[0]
    )

    mean_export_limit = merged["max_export_mw"].mean()

    bc = {
        "inlet_velocity_mean": float(mean_wind),
        "inlet_velocity_std": float(std_wind),
        "capacity_factor": float(capacity_factor),
        "mean_export_limit_mw": float(mean_export_limit),
        "constraint_fraction": float(merged["constraint_active"].mean()),
    }
    logger.info(f"Boundary conditions: {bc}")

    n_scenarios = 20
    np.random.seed(44)
    scenario_speeds = np.random.choice(wind_speeds, n_scenarios, replace=False)
    scenario_directions = np.random.uniform(0, 360, n_scenarios)
    wind_scenarios = np.column_stack([scenario_speeds, scenario_directions])

    merged.to_csv(processed_dir / "merged_wind_grid.csv", index=False)
    np.savez(
        processed_dir / "pinn_inputs.npz",
        wind_scenarios=wind_scenarios,
        boundary_conditions=np.array(list(bc.values())),
        bc_keys=np.array(list(bc.keys())),
    )
    logger.info(f"Saved processed data to {processed_dir}")

    return {
        "merged_df": merged,
        "boundary_conditions": bc,
        "wind_scenarios": wind_scenarios,
    }
