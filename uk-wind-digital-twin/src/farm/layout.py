"""
Wind farm layout module.

Defines turbine positions for UK offshore wind farms (Dogger Bank inspired)
and provides geometry helpers for the PINN domain and MARL environment.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Turbine:
    """
    Representation of a single wind turbine.

    Attributes:
        id: Unique turbine identifier within the farm.
        x: Easting position in metres (or normalised units).
        y: Northing position in metres (or normalised units).
        rotor_diameter: Rotor swept diameter in metres.
        rated_power_mw: Nameplate rated power in MW.
        hub_height: Hub height above sea level in metres.
        yaw_angle_deg: Current yaw misalignment in degrees.
    """

    id: int
    x: float
    y: float
    rotor_diameter: float = 220.0
    rated_power_mw: float = 13.0
    hub_height: float = 135.0
    yaw_angle_deg: float = 0.0


@dataclass
class WindFarmLayout:
    """
    Wind farm layout configuration.

    Attributes:
        name: Human-readable farm identifier.
        turbines: Ordered list of :class:`Turbine` instances.
        rotor_diameter: Reference rotor diameter used for normalisation.
    """

    name: str
    turbines: List[Turbine] = field(default_factory=list)
    rotor_diameter: float = 220.0

    @property
    def num_turbines(self) -> int:
        """Return the number of turbines in the layout."""
        return len(self.turbines)

    @property
    def positions(self) -> np.ndarray:
        """Return an ``(N, 2)`` array of turbine ``(x, y)`` positions."""
        return np.array([[t.x, t.y] for t in self.turbines])

    @property
    def total_rated_power_mw(self) -> float:
        """Return the aggregate rated capacity of the farm in MW."""
        return sum(t.rated_power_mw for t in self.turbines)

    def normalised_positions(self) -> np.ndarray:
        """Return turbine positions normalised by the rotor diameter."""
        return self.positions / self.rotor_diameter

    def domain_bounds(self, margin_D: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute domain bounds with a margin in rotor diameters.

        Args:
            margin_D: Margin to add around the outermost turbines,
                expressed in multiples of the rotor diameter.

        Returns:
            A tuple ``(lower, upper)`` of shape-``(2,)`` arrays giving
            the bounding box in normalised coordinates.
        """
        norm_pos = self.normalised_positions()
        lower = norm_pos.min(axis=0) - margin_D
        upper = norm_pos.max(axis=0) + margin_D
        return lower, upper


def create_grid_layout(config: dict) -> WindFarmLayout:
    """
    Create a regular grid wind farm layout from a configuration dict.

    Turbines are placed on a square grid with spacing equal to
    ``turbine_spacing_D * rotor_diameter``.

    Args:
        config: Farm section of the YAML configuration.  Expected keys
            include ``num_turbines``, ``turbine_spacing_D``,
            ``rotor_diameter``, ``rated_power_mw``, and ``hub_height``.

    Returns:
        A :class:`WindFarmLayout` instance.
    """
    n = config.get("num_turbines", 9)
    side = int(np.ceil(np.sqrt(n)))
    spacing_D = config.get("turbine_spacing_D", 7.0)
    D = config.get("rotor_diameter", 220.0)
    rated = config.get("rated_power_mw", 13.0)
    hub_h = config.get("hub_height", 135.0)

    spacing = spacing_D * D

    turbines = []
    tid = 0
    for row in range(side):
        for col in range(side):
            if tid >= n:
                break
            turbines.append(Turbine(
                id=tid,
                x=col * spacing,
                y=row * spacing,
                rotor_diameter=D,
                rated_power_mw=rated,
                hub_height=hub_h,
            ))
            tid += 1

    return WindFarmLayout(
        name=config.get("name", "dogger_bank_demo"),
        turbines=turbines,
        rotor_diameter=D,
    )


def create_dogger_bank_demo() -> WindFarmLayout:
    """
    Create a small demo layout inspired by Dogger Bank Phase A.

    Returns a 3x3 grid of GE Haliade-X 13 MW turbines with 7D spacing.

    Returns:
        A :class:`WindFarmLayout` instance.
    """
    config = {
        "name": "dogger_bank_demo",
        "num_turbines": 9,
        "turbine_spacing_D": 7.0,
        "rotor_diameter": 220.0,
        "rated_power_mw": 13.0,
        "hub_height": 135.0,
    }
    return create_grid_layout(config)
