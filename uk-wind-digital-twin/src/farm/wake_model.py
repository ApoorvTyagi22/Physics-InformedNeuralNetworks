"""
Jensen wake model with Jimenez wake steering.

Implements the Jensen/Park single-wake velocity deficit model combined
with Jimenez-style lateral wake deflection for yaw-based wake steering.
Wake overlap uses a Gaussian profile following the Bastankhah and
Porte-Agel formulation.

References:
    Jensen, N. O. (1983). A note on wind generator interaction.
        Riso National Laboratory, Roskilde, Denmark.
    Jimenez, A., Crespo, A., & Migoya, E. (2010). Application of a
        LES technique to characterize the wake deflection of a wind
        turbine in yaw. *Wind Energy*, 13(6), 559-572.
    Bastankhah, M. & Porte-Agel, F. (2016). Experimental and
        theoretical study of wind turbine wakes in yawed conditions.
        *Journal of Fluid Mechanics*, 806, 506-541.
"""

import numpy as np
from typing import Optional
from src.farm.layout import WindFarmLayout


def jensen_wake_deficit(
    x_downstream: float,
    rotor_diameter: float,
    thrust_coefficient: float = 0.8,
    wake_decay_constant: float = 0.075,
) -> float:
    """
    Compute the fractional velocity deficit at a distance downstream.

    Args:
        x_downstream: Streamwise distance downstream of the rotor in
            metres.  Non-positive values yield zero deficit.
        rotor_diameter: Rotor swept diameter in metres.
        thrust_coefficient: Thrust coefficient *Ct* (typically 0.7--0.9).
        wake_decay_constant: Linear wake expansion rate *k*
            (0.075 onshore, 0.04 offshore).

    Returns:
        Fractional velocity deficit in the range [0, 1].
    """
    if x_downstream <= 0:
        return 0.0

    D = rotor_diameter
    k = wake_decay_constant
    Ct = thrust_coefficient

    r_wake = D / 2 + k * x_downstream
    deficit = (1 - np.sqrt(1 - Ct)) * (D / (2 * r_wake)) ** 2
    return float(deficit)


def compute_wake_deflection(
    yaw_angle_rad: float,
    x_downstream: float,
    rotor_diameter: float,
    thrust_coefficient: float = 0.8,
) -> float:
    """
    Compute lateral wake deflection using the Jimenez model.

    The wake centre shifts laterally as it propagates downstream.
    The deflection grows approximately linearly with distance:

    .. math::

        \\delta \\approx \\frac{C_t}{2} \\sin(\\gamma) \\cos^2(\\gamma) \\, x

    Args:
        yaw_angle_rad: Yaw misalignment angle in radians.
        x_downstream: Streamwise distance downstream in metres.
        rotor_diameter: Rotor diameter in metres.
        thrust_coefficient: Thrust coefficient *Ct*.

    Returns:
        Lateral deflection in metres (positive in the yaw direction).
    """
    if x_downstream <= 0:
        return 0.0

    Ct = thrust_coefficient
    sin_y = np.sin(yaw_angle_rad)
    cos_y = np.cos(yaw_angle_rad)

    theta_0 = 0.5 * Ct * sin_y * cos_y ** 2
    deflection = theta_0 * x_downstream

    return float(deflection)


def gaussian_wake_overlap(
    lateral_distance: float,
    wake_sigma: float,
) -> float:
    """
    Compute a Gaussian overlap factor (Bastankhah--Porte-Agel style).

    Returns a smooth value in [0, 1] representing how much a downstream
    turbine overlaps with the wake centre.

    Args:
        lateral_distance: Absolute distance from the wake centreline
            in metres.
        wake_sigma: Characteristic wake width parameter in metres.

    Returns:
        Overlap factor in [0, 1].
    """
    return float(np.exp(-0.5 * (lateral_distance / max(wake_sigma, 1e-6)) ** 2))


def compute_farm_power(
    layout: WindFarmLayout,
    wind_speed: float,
    wind_direction_deg: float,
    yaw_angles_deg: Optional[np.ndarray] = None,
    thrust_coefficient: float = 0.8,
    wake_decay_constant: float = 0.04,
    air_density: float = 1.225,
) -> dict:
    """
    Compute total farm power using the Jensen wake model with Jimenez steering.

    The algorithm rotates turbine positions into a wind-aligned frame,
    iterates upstream-to-downstream, and accumulates velocity deficits
    using root-sum-of-squares (RSS) superposition.  Yaw misalignment
    reduces the available power proportionally to cos^2(gamma).

    Args:
        layout: :class:`WindFarmLayout` instance.
        wind_speed: Free-stream wind speed in m/s.
        wind_direction_deg: Incoming wind direction in degrees
            (0 = from North, clockwise).
        yaw_angles_deg: Per-turbine yaw misalignment in degrees.
            Defaults to zero for all turbines.
        thrust_coefficient: Thrust coefficient *Ct*.
        wake_decay_constant: Linear wake expansion rate *k*.
        air_density: Air density in kg/m^3.

    Returns:
        A dictionary with keys ``"total_power_mw"``,
        ``"turbine_powers_mw"`` (array), and
        ``"effective_wind_speeds"`` (array).
    """
    n = layout.num_turbines
    D = layout.rotor_diameter
    positions = layout.positions

    if yaw_angles_deg is None:
        yaw_angles_deg = np.zeros(n)

    wind_dir_rad = np.radians(wind_direction_deg)
    cos_d, sin_d = np.cos(wind_dir_rad), np.sin(wind_dir_rad)
    rot_matrix = np.array([[cos_d, -sin_d], [sin_d, cos_d]])
    rotated = (rot_matrix @ positions.T).T

    x_aligned = rotated[:, 0]
    y_aligned = rotated[:, 1]

    order = np.argsort(x_aligned)

    effective_speed = np.full(n, wind_speed, dtype=float)

    for i_idx in range(n):
        i = order[i_idx]
        for j_idx in range(i_idx + 1, n):
            j = order[j_idx]

            dx = x_aligned[j] - x_aligned[i]
            if dx <= 0:
                continue

            dy = y_aligned[j] - y_aligned[i]

            r_wake = D / 2 + wake_decay_constant * dx
            wake_sigma = 0.4 * r_wake

            yaw_rad = np.radians(yaw_angles_deg[i])
            deflection = compute_wake_deflection(
                yaw_rad, dx, D, thrust_coefficient
            )

            distance_to_wake_centre = abs(dy - deflection)
            overlap = gaussian_wake_overlap(distance_to_wake_centre, wake_sigma)

            if overlap > 0.01:
                deficit = jensen_wake_deficit(
                    dx, D, thrust_coefficient, wake_decay_constant
                )
                deficit *= overlap

                effective_speed[j] = np.sqrt(
                    max(0, effective_speed[j] ** 2 - (deficit * wind_speed) ** 2)
                )

    A = np.pi * (D / 2) ** 2
    Cp = 0.45

    yaw_power_factor = np.cos(np.radians(yaw_angles_deg)) ** 2

    turbine_powers_w = (
        0.5 * air_density * A * Cp * effective_speed ** 3 * yaw_power_factor
    )
    turbine_powers_mw = turbine_powers_w / 1e6

    rated = layout.turbines[0].rated_power_mw
    turbine_powers_mw = np.minimum(turbine_powers_mw, rated)

    return {
        "total_power_mw": float(np.sum(turbine_powers_mw)),
        "turbine_powers_mw": turbine_powers_mw,
        "effective_wind_speeds": effective_speed,
    }
