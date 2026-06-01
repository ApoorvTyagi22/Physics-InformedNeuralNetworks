"""
National Grid ESO data fetcher.

Downloads wind generation data from the ESO Data Portal.  In ``demo``
mode, generates realistic synthetic half-hourly wind generation data
with diurnal, seasonal, and stochastic components.
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


def fetch_eso_data(config: dict) -> pd.DataFrame:
    """
    Fetch wind generation data from National Grid ESO.

    When ``config["mode"]`` is ``"api"``, the function queries the ESO
    CKAN datastore endpoint.  Otherwise it falls back to synthetic data
    generation.

    Args:
        config: Data section of the YAML configuration.  Expected keys
            include ``mode``, ``raw_dir``, and (for API mode)
            ``eso_api_token_env``.

    Returns:
        A DataFrame with columns ``timestamp``,
        ``wind_generation_mw``, ``capacity_mw``, and ``wind_speed_ms``.
    """
    mode = config.get("mode", "demo")
    raw_dir = Path(config.get("raw_dir", "data/raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)

    if mode == "api":
        return _fetch_from_api(config, raw_dir)
    return _generate_synthetic_eso(raw_dir)


def _fetch_from_api(config: dict, raw_dir: Path) -> pd.DataFrame:
    """
    Fetch live data from the ESO CKAN API.

    Requires an API token stored in the environment variable named by
    ``config["eso_api_token_env"]``.  Falls back to synthetic data on
    failure.

    Args:
        config: Data section of the YAML configuration.
        raw_dir: Directory in which to cache the downloaded CSV.

    Returns:
        A DataFrame of wind generation records.
    """
    import requests

    token_env = config.get("eso_api_token_env", "ESO_API_TOKEN")
    token = os.environ.get(token_env)
    if not token:
        logger.warning(
            f"No API token found in ${token_env}. Falling back to demo mode."
        )
        return _generate_synthetic_eso(raw_dir)

    base_url = "https://api.neso.energy/api/3/action"
    headers = {"Authorization": token}
    resource_id = "f93d1835-75bc-43e5-84ad-12472b180a98"
    url = f"{base_url}/datastore_search"
    params = {"resource_id": resource_id, "limit": 5000}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        records = resp.json()["result"]["records"]
        df = pd.DataFrame(records)
        csv_path = raw_dir / "eso_wind_generation.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved ESO data to {csv_path} ({len(df)} rows)")
        return df
    except Exception as e:
        logger.error(f"ESO API request failed: {e}. Falling back to demo mode.")
        return _generate_synthetic_eso(raw_dir)


def _generate_synthetic_eso(raw_dir: Path) -> pd.DataFrame:
    """
    Generate synthetic half-hourly wind generation data.

    The synthetic time series spans 30 days and models diurnal wind
    speed variation (peaks overnight), seasonal variation (higher in
    winter), and a stochastic turbulence component.

    Args:
        raw_dir: Directory in which to save the generated CSV.

    Returns:
        A DataFrame with 1 440 rows (30 days x 48 half-hours).
    """
    logger.info("Generating synthetic ESO wind generation data (demo mode)")
    np.random.seed(42)

    n_points = 1440
    timestamps = pd.date_range("2024-01-01", periods=n_points, freq="30min")

    hours = np.array([t.hour + t.minute / 60 for t in timestamps])
    days = np.array([t.dayofyear for t in timestamps])

    diurnal = -1.5 * np.cos(2 * np.pi * hours / 24)
    seasonal = 2.0 * np.cos(2 * np.pi * (days - 15) / 365)
    turbulence = np.random.normal(0, 1.5, n_points)

    wind_speed = 10.0 + diurnal + seasonal + turbulence
    wind_speed = np.clip(wind_speed, 3.0, 25.0)

    rated_speed = 12.5
    capacity_mw = 3600.0
    power_factor = np.where(
        wind_speed < rated_speed,
        (wind_speed / rated_speed) ** 3,
        1.0,
    )
    power_factor = np.where(wind_speed < 3.5, 0.0, power_factor)
    power_factor = np.where(wind_speed > 24.5, 0.0, power_factor)

    wind_generation = capacity_mw * power_factor + np.random.normal(0, 50, n_points)
    wind_generation = np.clip(wind_generation, 0, capacity_mw)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "wind_generation_mw": np.round(wind_generation, 2),
        "capacity_mw": capacity_mw,
        "wind_speed_ms": np.round(wind_speed, 2),
    })

    csv_path = raw_dir / "eso_wind_generation.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved synthetic ESO data to {csv_path} ({len(df)} rows)")
    return df
