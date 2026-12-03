import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyant import models


def test_piecewise_power_gain_from_coefficients():
    beam = models.PiecewisePolynomial([0, 0.25, 0.5], [[0, -20], [-20, 10]])
    zenith = np.array([0.0, 0.0, 1.0])
    params = models.PolynomialParams(zenith)
    theta = np.array([0.0, 0.125, 0.25, 0.375, 0.5])
    directions = np.array([np.sin(theta), np.zeros_like(theta), np.cos(theta)])
    # Gain drops 20 dB over the first segment and recovers 10 dB over the second.
    expected = 10 ** (np.array([0.0, -10.0, -20.0, -15.0, -10.0]) / 10)
    assert_allclose(beam.gain(directions, params), expected)
    assert_allclose(beam.gain(zenith, models.PolynomialParams(directions)), expected)
    assert_allclose(beam.gain(directions[:, -1], params), expected[-1])
    assert np.isnan(beam.gain(-zenith, params))


def test_piecewise_polynomial_rejects_discontinuous_coefficients():
    with pytest.raises(ValueError, match="continuous"):
        models.PiecewisePolynomial([0, 0.25, 0.5], [[0, -20], [-10, 5]])


def test_fit_recovers_polynomials_of_different_degrees_between_samples():
    breaks = [0.0, 0.2, 0.6, 1.3]

    def reference(angles):
        t_first = angles / 0.2
        t_second = (angles - 0.2) / 0.4
        first = -8 * t_first - 4 * t_first**2
        second = -12 + 4 * t_second - 3 * t_second**2 + t_second**3
        return np.select([angles < 0.2, angles < 0.6], [first, second], default=-10)

    angles = np.linspace(0.0, 1.3, 100)
    beam = models.PiecewisePolynomial.fit(angles, reference(angles), breaks, [2, 3, 0])
    query = np.array([0.043, 0.157, 0.2, 0.365, 0.526, 0.6, 1.23])
    assert_allclose(beam.off_axis_gain(query), 10 ** (reference(query) / 10))


def test_fit_constrains_inconsistent_segments_to_a_shared_join():
    # Two equally sampled segments disagree by 20 dB at the join.
    # Symmetry of the least-squares problem puts the common endpoint at -10 dB.
    left = np.linspace(0.01, 0.49, 25)
    angles = np.concatenate((left, 1 - left))
    gains_db = np.repeat([0.0, -20.0], left.size)
    beam = models.PiecewisePolynomial.fit(angles, gains_db, [0.0, 0.5, 1.0], degree=1)
    assert_allclose(beam.off_axis_gain(np.array([0.5 - 1e-8, 0.5, 0.5 + 1e-8])), 0.1, rtol=1e-6)
