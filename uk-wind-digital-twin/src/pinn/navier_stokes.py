"""
Navier-Stokes residual functions for DeepXDE.

Defines the 2D steady-state incompressible Navier-Stokes equations
as PDE residuals for Physics-Informed Neural Network training.

Governing equations (non-dimensional form):

    Momentum (x):  u du/dx + v du/dy + dp/dx - (1/Re)(d2u/dx2 + d2u/dy2) = 0
    Momentum (y):  u dv/dx + v dv/dy + dp/dy - (1/Re)(d2v/dx2 + d2v/dy2) = 0
    Continuity:    du/dx + dv/dy = 0
"""

import deepxde as dde


def navier_stokes_2d_residual(Re: float = 100.0):
    """
    Create a Navier-Stokes PDE residual function for DeepXDE.

    The returned callable computes the momentum and continuity residuals
    at each collocation point, suitable for use with ``dde.data.PDE``.

    Args:
        Re: Reynolds number governing the ratio of inertial to viscous forces.

    Returns:
        A PDE residual function with signature ``(x, y) -> [f_u, f_v, f_cont]``
        compatible with ``dde.data.PDE``.
    """

    def pde(x, y):
        """
        Evaluate the Navier-Stokes residuals.

        Args:
            x: Spatial coordinate tensor of shape ``(N, 2)``.
            y: Network output tensor of shape ``(N, 3)`` containing
               the predicted streamwise velocity *u*, transverse velocity *v*,
               and pressure *p*.

        Returns:
            A list of three residual tensors ``[f_u, f_v, f_cont]``,
            each of shape ``(N, 1)``.
        """
        u = y[:, 0:1]
        v = y[:, 1:2]
        p = y[:, 2:3]

        du_x = dde.grad.jacobian(y, x, i=0, j=0)
        du_y = dde.grad.jacobian(y, x, i=0, j=1)
        dv_x = dde.grad.jacobian(y, x, i=1, j=0)
        dv_y = dde.grad.jacobian(y, x, i=1, j=1)
        dp_x = dde.grad.jacobian(y, x, i=2, j=0)
        dp_y = dde.grad.jacobian(y, x, i=2, j=1)

        du_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)
        du_yy = dde.grad.hessian(y, x, component=0, i=1, j=1)
        dv_xx = dde.grad.hessian(y, x, component=1, i=0, j=0)
        dv_yy = dde.grad.hessian(y, x, component=1, i=1, j=1)

        f_u = u * du_x + v * du_y + dp_x - (1.0 / Re) * (du_xx + du_yy)
        f_v = u * dv_x + v * dv_y + dp_y - (1.0 / Re) * (dv_xx + dv_yy)
        f_cont = du_x + dv_y

        return [f_u, f_v, f_cont]

    return pde


def navier_stokes_with_turbine_forcing(Re: float = 100.0):
    """
    Create a Navier-Stokes residual with actuator-disk turbine forcing.

    The turbine momentum sink is incorporated through ``PointSetBC``
    boundary conditions at turbine locations during training, rather than
    being embedded directly in the PDE residual.  This function therefore
    returns the standard incompressible Navier-Stokes residual, but is
    provided as a distinct entry point so that callers can explicitly
    signal the intent to include turbine forcing in the problem setup.

    Args:
        Re: Reynolds number.

    Returns:
        A PDE residual function with the same signature as
        :func:`navier_stokes_2d_residual`.
    """

    def pde(x, y):
        """
        Evaluate the Navier-Stokes residuals.

        Args:
            x: Spatial coordinate tensor of shape ``(N, 2)``.
            y: Network output tensor of shape ``(N, 3)`` — ``(u, v, p)``.

        Returns:
            A list of three residual tensors ``[f_u, f_v, f_cont]``.
        """
        u = y[:, 0:1]
        v = y[:, 1:2]

        du_x = dde.grad.jacobian(y, x, i=0, j=0)
        du_y = dde.grad.jacobian(y, x, i=0, j=1)
        dv_x = dde.grad.jacobian(y, x, i=1, j=0)
        dv_y = dde.grad.jacobian(y, x, i=1, j=1)
        dp_x = dde.grad.jacobian(y, x, i=2, j=0)
        dp_y = dde.grad.jacobian(y, x, i=2, j=1)

        du_xx = dde.grad.hessian(y, x, component=0, i=0, j=0)
        du_yy = dde.grad.hessian(y, x, component=0, i=1, j=1)
        dv_xx = dde.grad.hessian(y, x, component=1, i=0, j=0)
        dv_yy = dde.grad.hessian(y, x, component=1, i=1, j=1)

        f_u = u * du_x + v * du_y + dp_x - (1.0 / Re) * (du_xx + du_yy)
        f_v = u * dv_x + v * dv_y + dp_y - (1.0 / Re) * (dv_xx + dv_yy)
        f_cont = du_x + dv_y

        return [f_u, f_v, f_cont]

    return pde
