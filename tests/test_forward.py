"""Physics checks for gravinv.forward."""

import numpy as np
import pytest

from gravinv import forward
from gravinv.forward import G, SI_TO_MGAL
from conftest import trapezoid


def brute_force_rectangle(x_obs, x1, x2, h, drho, n=1500):
    """g_z = 2 G drho * double integral of z / ((x'-x)^2 + z^2) over the rectangle."""
    xs = np.linspace(x1, x2, n)
    zs = np.linspace(0.0, h, n)
    X, Z = np.meshgrid(xs, zs)
    out = []
    for xo in x_obs:
        inner = trapezoid(Z / ((X - xo) ** 2 + Z**2 + 1e-12), xs, axis=1)
        out.append(2 * G * drho * trapezoid(inner, zs) * SI_TO_MGAL)
    return np.array(out)


def test_rectangle_matches_numerical_integration_outside():
    x_obs = np.array([-300.0, -20.0, 150.0, 400.0])
    analytic = forward.basin_gz(x_obs, np.array([0.0, 100.0]), [250.0], -400.0)
    numeric = brute_force_rectangle(x_obs, 0.0, 100.0, 250.0, -400.0)
    np.testing.assert_allclose(analytic, numeric, rtol=2e-3)


def test_rectangle_matches_numerical_integration_above_column():
    # station directly above the column: integrand is near-singular at the surface
    x_obs = np.array([50.0])
    analytic = forward.basin_gz(x_obs, np.array([0.0, 100.0]), [250.0], -400.0)
    numeric = brute_force_rectangle(x_obs, 0.0, 100.0, 250.0, -400.0)
    np.testing.assert_allclose(analytic, numeric, rtol=5e-3)


def test_wide_column_is_bouguer_slab():
    drho, h = 1000.0, 100.0
    g = forward.basin_gz([0.0], np.array([-1e7, 1e7]), [h], drho)
    np.testing.assert_allclose(g, 2 * np.pi * G * drho * h * SI_TO_MGAL, rtol=1e-4)


def test_basin_gauss_theorem_2d():
    """For a 2-D body, the integral of g_z along the profile equals 2 pi G drho * area."""
    edges = np.array([-300.0, -100.0, 0.0, 250.0])
    depths = np.array([200.0, 400.0, 150.0])
    drho = 300.0
    x = np.concatenate([-np.geomspace(1e8, 1, 4000), np.linspace(-1, 1, 101)[1:-1], np.geomspace(1, 1e8, 4000)])
    gz = forward.basin_gz(x, edges, depths, drho)
    area = np.sum(np.diff(edges) * depths)
    np.testing.assert_allclose(trapezoid(gz, x), 2 * np.pi * G * drho * area * SI_TO_MGAL, rtol=1e-3)


def test_sphere_gauss_theorem_3d():
    """Integral of g_z over the whole surface plane = 2 pi G M (radial symmetry)."""
    depth, radius, drho = 300.0, 150.0, 500.0
    mass = 4.0 / 3.0 * np.pi * radius**3 * drho
    r = np.concatenate([np.linspace(0, 1, 50), np.geomspace(1.0, 1e9, 6000)[1:]])
    gz = forward.sphere_gz(r, 0.0, depth, drho, radius)
    total = trapezoid(gz * 2 * np.pi * r, r)
    np.testing.assert_allclose(total, 2 * np.pi * G * mass * SI_TO_MGAL, rtol=1e-3)


def test_sphere_peak_is_point_mass_value():
    depth, radius, drho = 300.0, 150.0, 500.0
    mass = 4.0 / 3.0 * np.pi * radius**3 * drho
    g = forward.sphere_gz([60.0], 60.0, depth, drho, radius)
    np.testing.assert_allclose(g, G * mass / depth**2 * SI_TO_MGAL, rtol=1e-12)


def test_sphere_only_mass_matters():
    """Radius and density trade off exactly: same R^3 drho -> identical data."""
    x = np.linspace(-1000, 1000, 41)
    a = forward.sphere_gz(x, 0.0, 300.0, 500.0, 150.0)
    b = forward.sphere_gz(x, 0.0, 300.0, 500.0 * (150.0 / 100.0) ** 3, 100.0)
    np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("drho", [500.0, -400.0])
def test_sign_conventions(drho):
    x = np.linspace(-1000, 1000, 21)
    s = forward.sphere_gz(x, 0.0, 300.0, drho, 100.0)
    b = forward.basin_gz(x, np.linspace(-500, 500, 6), np.full(5, 200.0), drho)
    assert np.all(np.sign(s) == np.sign(drho))
    assert np.all(np.sign(b) == np.sign(drho))


def test_sphere_jacobian_vs_finite_differences():
    x = np.linspace(-1500, 1500, 13)
    p = np.array([30.0, 300.0, 500.0])
    J = forward.sphere_jacobian(x, *p, 150.0)
    h = 1e-4
    J_fd = np.column_stack([
        (forward.sphere_gz(x, *(p + h * e), 150.0) - forward.sphere_gz(x, *(p - h * e), 150.0)) / (2 * h)
        for e in np.eye(3)
    ])
    np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-9 * np.abs(J).max())


def test_basin_jacobian_vs_finite_differences():
    rng = np.random.default_rng(0)
    edges = np.linspace(-1000, 1000, 11)
    depths = rng.uniform(100, 800, 10)
    x = np.linspace(-1500, 1500, 9)
    J = forward.basin_jacobian(x, edges, depths, -400.0)
    h = 1e-3
    J_fd = np.column_stack([
        (forward.basin_gz(x, edges, depths + h * e, -400.0) - forward.basin_gz(x, edges, depths - h * e, -400.0)) / (2 * h)
        for e in np.eye(10)
    ])
    np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-9 * np.abs(J).max())
