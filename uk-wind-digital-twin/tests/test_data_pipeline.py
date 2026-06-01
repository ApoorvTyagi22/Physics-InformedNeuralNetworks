"""Tests for the data pipeline (ESO fetcher, UKPN fetcher, preprocessing)."""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class TestESOFetcher:
    """Validate ESO data fetcher output in demo mode."""

    def test_synthetic_generation(self, tmp_path):
        """Synthetic data should contain 1 440 well-formed rows."""
        from src.data.eso_fetcher import fetch_eso_data

        config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        df = fetch_eso_data(config)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1440
        assert "wind_generation_mw" in df.columns
        assert "wind_speed_ms" in df.columns
        assert "timestamp" in df.columns

    def test_wind_speed_range(self, tmp_path):
        """Wind speeds must lie within turbine cut-in to cut-out bounds."""
        from src.data.eso_fetcher import fetch_eso_data

        config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        df = fetch_eso_data(config)

        assert df["wind_speed_ms"].min() >= 3.0
        assert df["wind_speed_ms"].max() <= 25.0

    def test_power_non_negative(self, tmp_path):
        """Wind generation must never be negative."""
        from src.data.eso_fetcher import fetch_eso_data

        config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        df = fetch_eso_data(config)

        assert (df["wind_generation_mw"] >= 0).all()

    def test_csv_saved(self, tmp_path):
        """A CSV file should be written to the raw directory."""
        from src.data.eso_fetcher import fetch_eso_data

        config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        fetch_eso_data(config)

        assert (tmp_path / "raw" / "eso_wind_generation.csv").exists()


class TestUKPNFetcher:
    """Validate UKPN data fetcher output in demo mode."""

    def test_synthetic_generation(self, tmp_path):
        """Synthetic data should contain 1 440 well-formed rows."""
        from src.data.ukpn_fetcher import fetch_ukpn_data

        config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        df = fetch_ukpn_data(config)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1440
        assert "max_export_mw" in df.columns
        assert "constraint_active" in df.columns

    def test_constraint_binary(self, tmp_path):
        """The constraint_active column must contain only 0 or 1."""
        from src.data.ukpn_fetcher import fetch_ukpn_data

        config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        df = fetch_ukpn_data(config)

        assert set(df["constraint_active"].unique()).issubset({0, 1})


class TestPreprocessing:
    """Validate the merge-and-derive preprocessing step."""

    def test_merge_and_derive(self, tmp_path):
        """Preprocessing should produce a merged DataFrame and valid BCs."""
        from src.data.eso_fetcher import fetch_eso_data
        from src.data.ukpn_fetcher import fetch_ukpn_data
        from src.data.preprocess import preprocess

        data_config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        config = {
            "data": {**data_config, "processed_dir": str(tmp_path / "proc")},
            "farm": {"rotor_diameter": 220.0},
        }

        eso_df = fetch_eso_data(data_config)
        ukpn_df = fetch_ukpn_data(data_config)
        result = preprocess(config, eso_df, ukpn_df)

        assert "merged_df" in result
        assert "boundary_conditions" in result
        assert "wind_scenarios" in result

        bc = result["boundary_conditions"]
        assert "inlet_velocity_mean" in bc
        assert bc["inlet_velocity_mean"] > 0
        assert 0 < bc["capacity_factor"] < 1

    def test_processed_files_saved(self, tmp_path):
        """Processed CSV and NPZ files should be written to disk."""
        from src.data.eso_fetcher import fetch_eso_data
        from src.data.ukpn_fetcher import fetch_ukpn_data
        from src.data.preprocess import preprocess

        data_config = {"mode": "demo", "raw_dir": str(tmp_path / "raw")}
        config = {
            "data": {**data_config, "processed_dir": str(tmp_path / "proc")},
            "farm": {"rotor_diameter": 220.0},
        }

        eso_df = fetch_eso_data(data_config)
        ukpn_df = fetch_ukpn_data(data_config)
        preprocess(config, eso_df, ukpn_df)

        assert (tmp_path / "proc" / "merged_wind_grid.csv").exists()
        assert (tmp_path / "proc" / "pinn_inputs.npz").exists()
