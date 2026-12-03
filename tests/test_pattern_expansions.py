import numpy as np
from numpy.testing import assert_allclose

from pyant import models, statistics


def test_polynomial_pattern_and_normalization():
    beam = models.Polynomial([1, 1])
    pointing = np.array([0.0, 0.0, 1.0])
    params = models.PolynomialParams(pointing)
    k = np.column_stack((pointing, [1.0, 0.0, 0.0], -pointing))

    assert_allclose(beam.gain(k, params), [4, 1, 0])
    # The sphere average of (1+z)**2 is 1 + 1/3.
    assert_allclose(beam.normalize(params), 3 / 4)
    estimate = statistics.monte_carlo_gain_normalization(beam, params)
    assert_allclose(estimate, 3 / 4, rtol=0.02)

    paired = models.PolynomialParams(k)
    assert_allclose(beam.gain(pointing, paired), [4, 1, 0])
    assert_allclose(beam.gain(k, paired), 4)
    assert_allclose(statistics.monte_carlo_gain_normalization(beam, paired), 3 / 4, rtol=0.02)


def test_harmonic_series_matches_cartesian_power_pattern():
    # Y_00 = 1/sqrt(4*pi) and Y_11 = -sqrt(3/(8*pi))*(x + i*y).
    beam = models.HarmonicSeries({(0, 0): np.sqrt(4 * np.pi), (1, 1): 1j * np.sqrt(8 * np.pi / 3)})
    params = models.HarmonicSeriesParams()
    k = np.column_stack((np.eye(3), -np.eye(3)))
    x, y, _ = k
    expected = (1 + y) ** 2 + x**2
    assert_allclose(beam.gain(k, params), expected, atol=1e-14)
    assert_allclose(beam.gain(k[:, 0], params), expected[0])

    # On a sphere, the mean of (1+y)**2 + x**2 is 1 + 2/3.
    assert_allclose(beam.normalize(params), 3 / 5)
    estimate = statistics.monte_carlo_gain_normalization(beam, params)
    assert_allclose(estimate, 3 / 5, rtol=0.02)

    copied = beam.copy()
    copied.coefficients[(1, 1)] = 0
    assert_allclose(copied.gain(k, params), 1)
    assert_allclose(beam.gain(k, params), expected, atol=1e-14)


def test_harmonic_series_rotates_the_expansion_and_preserves_its_normalization():
    # This expansion has power (1+y)**2 + x**2 in its own frame.
    beam = models.HarmonicSeries({(0, 0): np.sqrt(4 * np.pi), (1, 1): 1j * np.sqrt(8 * np.pi / 3)})
    angle = np.radians(35.0)
    sine, cosine = np.sin(angle), np.cos(angle)
    pointing = np.array([sine, 0.0, cosine])
    k = np.column_stack((np.eye(3), -np.eye(3)))
    # A tilt toward +x leaves the y axis fixed and rotates x toward -z.
    east, north, up = k
    expected = (1 + north) ** 2 + (cosine * east - sine * up) ** 2
    params = models.HarmonicSeriesParams(pointing)
    assert_allclose(beam.gain(k, params), expected, atol=1e-14)
    assert_allclose(beam.gain(pointing, params), 1)

    zenith = np.array([0.0, 0.0, 1.0])
    paired = models.HarmonicSeriesParams(np.column_stack((zenith, pointing, -zenith)))
    assert_allclose(beam.gain(zenith, paired), [1, 1 + sine**2, 1])
    # The antipodal half turn about x sends a northward look to -y.
    northward = np.array([0.0, 1.0, 0.0])
    directions = np.column_stack((northward, zenith, northward))
    assert_allclose(beam.gain(directions, paired), [4, 1 + sine**2, 0], atol=1e-14)
    assert_allclose(beam.normalize(paired), [3 / 5] * 3)
    estimate = statistics.monte_carlo_gain_normalization(beam, paired)
    assert_allclose(estimate, 3 / 5, rtol=0.02)
