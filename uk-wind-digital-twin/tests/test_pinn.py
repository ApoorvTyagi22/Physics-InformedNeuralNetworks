"""Tests for the PINN components (farm layout, wake model, NS residual)."""

import sys
import pytest
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class TestFarmLayout:
    """Validate wind farm layout construction and geometry helpers."""

    def test_grid_layout_creation(self):
        """A 3x3 grid should produce 9 turbines with correct positions."""
        from src.farm.layout import create_grid_layout

        config = {
            "num_turbines": 9,
            "turbine_spacing_D": 7.0,
            "rotor_diameter": 220.0,
            "rated_power_mw": 13.0,
            "hub_height": 135.0,
        }
        layout = create_grid_layout(config)

        assert layout.num_turbines == 9
        assert layout.positions.shape == (9, 2)
        assert layout.total_rated_power_mw == 9 * 13.0

    def test_normalised_positions(self):
        """Normalised positions should place the first turbine at the origin."""
        from src.farm.layout import create_dogger_bank_demo

        layout = create_dogger_bank_demo()
        norm = layout.normalised_positions()

        assert norm.shape == (9, 2)
        assert norm[0, 0] == 0.0
        assert norm[0, 1] == 0.0

    def test_domain_bounds(self):
        """Domain bounds must extend beyond the outermost turbines."""
        from src.farm.layout import create_dogger_bank_demo

        layout = create_dogger_bank_demo()
        lower, upper = layout.domain_bounds(margin_D=3.0)

        assert lower[0] < 0
        assert lower[1] < 0
        assert upper[0] > layout.normalised_positions()[:, 0].max()
        assert upper[1] > layout.normalised_positions()[:, 1].max()


class TestWakeModel:
    """Validate the Jensen wake model and farm power calculation."""

    def test_wake_deficit_positive(self):
        """Deficit at a downstream location must be positive and below unity."""
        from src.farm.wake_model import jensen_wake_deficit

        deficit = jensen_wake_deficit(1000.0, 220.0, 0.8, 0.04)
        assert 0 < deficit < 1

    def test_wake_deficit_decreases_with_distance(self):
        """Deficit should weaken as downstream distance increases."""
        from src.farm.wake_model import jensen_wake_deficit

        d1 = jensen_wake_deficit(500.0, 220.0)
        d2 = jensen_wake_deficit(2000.0, 220.0)
        assert d1 > d2

    def test_wake_deficit_zero_upstream(self):
        """Upstream and on-rotor locations must return zero deficit."""
        from src.farm.wake_model import jensen_wake_deficit

        assert jensen_wake_deficit(-100.0, 220.0) == 0.0
        assert jensen_wake_deficit(0.0, 220.0) == 0.0

    def test_farm_power_positive(self):
        """Total farm power must be positive with valid wind conditions."""
        from src.farm.layout import create_dogger_bank_demo
        from src.farm.wake_model import compute_farm_power

        layout = create_dogger_bank_demo()
        result = compute_farm_power(layout, wind_speed=10.0, wind_direction_deg=270.0)

        assert result["total_power_mw"] > 0
        assert len(result["turbine_powers_mw"]) == 9
        assert all(p >= 0 for p in result["turbine_powers_mw"])

    def test_yaw_reduces_individual_power(self):
        """Yawing a turbine should reduce its own power output."""
        from src.farm.layout import create_dogger_bank_demo
        from src.farm.wake_model import compute_farm_power

        layout = create_dogger_bank_demo()

        r0 = compute_farm_power(layout, 10.0, 270.0)
        yaw = np.full(9, 25.0)
        r1 = compute_farm_power(layout, 10.0, 270.0, yaw_angles_deg=yaw)

        assert all(
            r1["turbine_powers_mw"][i] <= r0["turbine_powers_mw"][i] * 1.01
            for i in range(9)
        )


class TestNavierStokesResidual:
    """Validate the Navier-Stokes residual definition (requires DeepXDE)."""

    @pytest.fixture(autouse=True)
    def skip_if_no_deepxde(self):
        """Skip this test class if DeepXDE is not installed."""
        pytest.importorskip("deepxde")

    def test_residual_function_returns_callable(self):
        """The factory should return a callable PDE residual."""
        from src.pinn.navier_stokes import navier_stokes_2d_residual

        pde_fn = navier_stokes_2d_residual(Re=100.0)
        assert callable(pde_fn)

    def test_residual_with_custom_reynolds(self):
        """Residual functions with different Re should both be callable."""
        from src.pinn.navier_stokes import navier_stokes_2d_residual

        pde_fn_100 = navier_stokes_2d_residual(Re=100.0)
        pde_fn_500 = navier_stokes_2d_residual(Re=500.0)

        assert callable(pde_fn_100)
        assert callable(pde_fn_500)
