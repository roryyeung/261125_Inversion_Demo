"""Gravity forward models.

Two simple bodies are provided:

* ``sphere_gz``  - a buried sphere (3-D body, profile measured over its centre).
* ``basin_gz``   - a 2-D sedimentary basin built from vertical rectangular
  columns that extend infinitely along strike (perpendicular to the profile).

All distances are in metres, densities in kg/m^3 and gravity is returned in
milligals (1 mGal = 1e-5 m/s^2). Depth is measured positive downwards.
"""

import numpy as np

G = 6.674e-11          # gravitational constant, m^3 kg^-1 s^-2
SI_TO_MGAL = 1e5       # m/s^2 -> mGal


# ---------------------------------------------------------------------------
# Sphere
# ---------------------------------------------------------------------------
def sphere_gz(x, x0, depth, drho, radius):
    """Vertical gravity anomaly (mGal) of a buried sphere.

    g_z(x) = G * M * depth / ((x - x0)^2 + depth^2)^(3/2),  M = 4/3 pi R^3 drho
    """
    x = np.asarray(x, dtype=float)
    mass = 4.0 / 3.0 * np.pi * radius**3 * drho
    r2 = (x - x0) ** 2 + depth**2
    return G * mass * depth / r2**1.5 * SI_TO_MGAL


def sphere_jacobian(x, x0, depth, drho, radius):
    """Analytic derivatives of ``sphere_gz`` w.r.t. (x0, depth, drho).

    Returns an array of shape (len(x), 3).
    """
    x = np.asarray(x, dtype=float)
    k = G * 4.0 / 3.0 * np.pi * radius**3 * SI_TO_MGAL   # gz = k * drho * z / r^3
    dx = x - x0
    r2 = dx**2 + depth**2
    d_x0 = 3.0 * k * drho * depth * dx / r2**2.5
    d_depth = k * drho * (r2 - 3.0 * depth**2) / r2**2.5
    d_drho = k * depth / r2**1.5
    return np.column_stack([d_x0, d_depth, d_drho])


# ---------------------------------------------------------------------------
# 2-D basin made of rectangular columns
# ---------------------------------------------------------------------------
def _rect_kernel(a, z):
    """Antiderivative used for a 2-D rectangle:  F(a, z) = z*atan(a/z) + a/2*ln(a^2+z^2).

    For a 2-D body, g_z = 2 G drho * integral integral z / (x'^2 + z^2) dx' dz,
    and integrating over a rectangle gives differences of F at its corners.
    """
    z = np.maximum(z, 0.0)
    term1 = z * np.arctan2(a, np.where(z > 0, z, 1.0)) * (z > 0)
    r2 = np.maximum(a**2 + z**2, 1e-30)
    term2 = 0.5 * a * np.log(r2)
    return term1 + term2


def basin_gz(x_obs, x_edges, depths, drho):
    """Gravity (mGal) of a basin made of columns from the surface down to ``depths``.

    Parameters
    ----------
    x_obs   : (n_obs,) station positions
    x_edges : (n_cols + 1,) column edges
    depths  : (n_cols,) depth to basement of each column (the unknowns)
    drho    : density contrast of the basin fill (negative for light sediments)
    """
    x_obs = np.asarray(x_obs, dtype=float)[:, None]
    depths = np.asarray(depths, dtype=float)[None, :]
    a_left = x_edges[None, :-1] - x_obs
    a_right = x_edges[None, 1:] - x_obs
    top = np.zeros_like(depths)
    per_column = (_rect_kernel(a_right, depths) - _rect_kernel(a_left, depths)
                  - _rect_kernel(a_right, top) + _rect_kernel(a_left, top))
    return 2.0 * G * drho * per_column.sum(axis=1) * SI_TO_MGAL


def basin_jacobian(x_obs, x_edges, depths, drho):
    """d(g_z)/d(depth_j): the effect of deepening one column. Shape (n_obs, n_cols)."""
    x_obs = np.asarray(x_obs, dtype=float)[:, None]
    h = np.maximum(np.asarray(depths, dtype=float)[None, :], 1e-6)
    a_left = x_edges[None, :-1] - x_obs
    a_right = x_edges[None, 1:] - x_obs
    return 2.0 * G * drho * (np.arctan2(a_right, h) - np.arctan2(a_left, h)) * SI_TO_MGAL
