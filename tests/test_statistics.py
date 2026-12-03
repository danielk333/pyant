import numpy as np
from numpy.testing import assert_allclose
from scipy.constants import c

from pyant import models, statistics


def test_samples_are_uniform_in_solid_angle():
    beam = models.Isotropic()
    params = models.IsotropicParams()
    gain, k = statistics.monte_carlo_sample_gain(beam, params, 20_000, seed=721)

    assert np.all(k[2] >= 0)
    assert_allclose(np.linalg.norm(k, axis=0), 1, atol=1e-15)
    # Uniform solid angle gives uniform z on [0, 1] and zero horizontal means by symmetry.
    assert_allclose(k.mean(axis=1), [0, 0, 0.5], atol=0.01)
    # The squares have the same means as on the full sphere, where x**2 + y**2 + z**2 = 1.
    assert_allclose((k**2).mean(axis=1), [1 / 3] * 3, atol=0.01)
    assert_allclose(gain, 1)
    assert_allclose(statistics.monte_carlo_integrate_gain_hemisphere(beam, params, 10), 2 * np.pi)


def test_default_element_pattern_integral_and_scalar_sampling():
    # A single default array element has power pattern z**2 with matched polarization.
    # Its solid-angle integral is 2*pi * integral_0^1 z**2 dz.
    beam = models.Array(np.zeros((3, 1, 1)))
    params = models.ArrayParams(np.array([0.0, 0.0, 1.0]), c, beam.polarization)
    integral = statistics.monte_carlo_integrate_gain_hemisphere(beam, params, 20_000, seed=721)
    assert_allclose(integral, 2 * np.pi / 3, rtol=0.02)
    gain, k = statistics.monte_carlo_sample_gain(beam, params, 10, seed=4, vectorized=False)
    assert_allclose(gain, k[2] ** 2)
    vector_gain, vector_k = statistics.monte_carlo_sample_gain(beam, params, 10, seed=4)
    assert_allclose(gain, vector_gain)
    assert_allclose(k, vector_k)


def test_monte_carlo_normalization_for_full_sphere_and_upper_hemisphere():
    beam = models.Array(np.zeros((3, 1, 1)))
    params = models.ArrayParams(np.array([0.0, 0.0, 1.0]), c, beam.polarization)

    # The default element has power z**2. Its mean over the sphere is 1/3,
    # and confining the same pattern to the upper hemisphere halves its integral.
    full = statistics.monte_carlo_gain_normalization(beam, params, seed=721)
    upper = statistics.monte_carlo_gain_normalization(
        beam, params, seed=721, upper_hemisphere_only=True
    )
    assert_allclose(full, 3, rtol=0.02)
    assert_allclose(upper, 6, rtol=0.02)

    # Use an independently sampled integral to check the normalized pattern.
    integral = statistics.monte_carlo_integrate_gain_hemisphere(beam, params, 100_000, seed=22)
    assert_allclose(upper * integral, 4 * np.pi, rtol=0.02)


def test_cylindrical_aperture_has_approximately_unit_sphere_mean_gain():
    beam = models.FiniteCylindricalParabola()
    pointing = np.array([0.0, 0.0, 1.0])
    # Treat the reflector as radiating into the forward hemisphere only.
    # At eight wavelengths across, the aperture normalization is still approximate.
    params = models.FiniteCylindricalParabolaParams(pointing, c, 8.0, 8.0, 8.0)
    integral = statistics.monte_carlo_integrate_gain_hemisphere(beam, params, 500_000, seed=11)
    assert_allclose(integral, 4 * np.pi, rtol=0.06)
