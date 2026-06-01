"""
UK Power Networks data fetcher.

Downloads flexibility dispatch data from the UKPN Open Data Portal.
In ``demo`` mode, generates synthetic grid constraint data for the
Dogger Bank region.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


def fetch_ukpn_data(config: dict) -> pd.DataFrame:
    """
    Fetch grid constraint data from UKPN or generate synthetic data.

    Args:
        config: Data section of the YAML configuration.  Expected keys
            include ``mode`` and ``raw_dir``.

    Returns:
        A DataFrame with columns ``timestamp``, ``region``,
        ``max_export_mw``, ``flex_dispatched_mw``, and
        ``constraint_active``.
    """
    mode = config.get("mode", "demo")
    raw_dir = Path(config.get("raw_dir", "data/raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)

    if mode == "api":
        return _fetch_from_api(raw_dir)
    return _generate_synthetic_ukpn(raw_dir)


def _fetch_from_api(raw_dir: Path) -> pd.DataFrame:
    """
    Fetch live data from the UKPN Open Data Portal.

    Falls back to synthetic data on failure.

    Args:
        raw_dir: Directory in which to cache the downloaded CSV.

    Returns:
        A DataFrame of flexibility dispatch records.
    """
    import requests

    url = (
        "https://smartgrid.ukpowernetworks.co.uk/wp-json/wp/v2/"
        "flexibility_dispatches"
    )

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        records = resp.json()
        df = pd.DataFrame(records)
        csv_path = raw_dir / "ukpn_flexibility.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved UKPN data to {csv_path} ({len(df)} rows)")
        return df
    except Exception as e:
        logger.error(f"UKPN API request failed: {e}. Falling back to demo mode.")
        return _generate_synthetic_ukpn(raw_dir)


def _generate_synthetic_ukpn(raw_dir: Path) -> pd.DataFrame:
    """
    Generate synthetic grid constraint data for the Dogger Bank region.

    Models network export limits that vary diurnally with demand,
    random flexibility dispatches when generation exceeds limits, and
    occasional constraint events (approximately 15 % of intervals).

    Args:
        raw_dir: Directory in which to save the generated CSV.

    Returns:
        A DataFrame with 1 440 rows (30 days x 48 half-hours).
    """
    logger.info("Generating synthetic UKPN grid constraint data (demo mode)")
    np.random.seed(43)

    n_points = 1440
    timestamps = pd.date_range("2024-01-01", periods=n_points, freq="30min")

    hours = np.array([t.hour + t.minute / 60 for t in timestamps])

    demand_factor = 1.0 + 0.3 * np.cos(2 * np.pi * (hours - 17) / 24)
    max_export = 2500.0 * demand_factor + np.random.normal(0, 100, n_points)
    max_export = np.clip(max_export, 1500, 3500)

    constraint_probability = 0.15
    constraint_active = np.random.random(n_points) < constraint_probability
    flex_dispatched = np.where(
        constraint_active,
        np.random.uniform(50, 500, n_points),
        0.0,
    )

    df = pd.DataFrame({
        "timestamp": timestamps,
        "region": "Dogger Bank GSP",
        "max_export_mw": np.round(max_export, 2),
        "flex_dispatched_mw": np.round(flex_dispatched, 2),
        "constraint_active": constraint_active.astype(int),
    })

    csv_path = raw_dir / "ukpn_flexibility.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved synthetic UKPN data to {csv_path} ({len(df)} rows)")
    return df
