import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from pyant import models

ZENITH = np.array([0.0, 0.0, 1.0])
APERTURE_RADIUS = 5.0


@pytest.mark.parametrize(
    ("beam", "params", "minima"),
    [
        (models.Airy(), models.AiryParams(ZENITH, c, APERTURE_RADIUS), [3.832, 7.016, 10.173]),
        (
            models.Cassegrain(),
            models.CassegrainParams(ZENITH, c, APERTURE_RADIUS, 0.0),
            [3.832, 7.016, 10.173],
        ),
        (
            models.Cassegrain(),
            models.CassegrainParams(ZENITH, c, APERTURE_RADIUS, APERTURE_RADIUS / 2),
            [3.144, 7.183, 10.965],
        ),
    ],
)
def test_published_aperture_minima(beam, params, minima):
    """Goldberg IL & McCulloch AW (1969), Applied Optics 8:1451-1458, Table I.

    https://doi.org/10.1364/AO.8.001451
    """

    def gain_at(q):
        # Table I uses q = 2*pi*radius*sin(theta)/wavelength, with wavelength 1 m here.
        x = q / (2 * np.pi * APERTURE_RADIUS)
        return beam.gain(np.array([x, 0.0, np.sqrt(1 - x**2)]), params)

    for expected in minima:
        result = minimize_scalar(gain_at, bounds=(expected - 0.2, expected + 0.2), method="bounded")
        assert result.success
        # The tabulated minima are rounded to three decimal places.
        assert_allclose(result.x, expected, rtol=0, atol=0.0005)


def test_annular_gain_matches_aperture_integral():
    """Integrate the projected aperture chords to obtain the Fraunhofer field."""
    outer, inner = 12.0, 3.6
    x = np.array([0.0, 0.012, 0.035, 0.072])
    k = np.array([x, np.zeros_like(x), np.sqrt(1 - x**2)])

    def disk_field(radius, direction):
        return quad(
            lambda u: 4 * np.sqrt(radius**2 - u**2) * np.cos(2 * np.pi * u * direction),
            0,
            radius,
        )[0]

    area = np.pi * (outer**2 - inner**2)
    peak_gain = 7
    expected = [
        peak_gain * ((disk_field(outer, xi) - disk_field(inner, xi)) / area) ** 2 for xi in x
    ]
    params = models.CassegrainParams(ZENITH, c, outer, inner)
    assert_allclose(models.Cassegrain(peak_gain=peak_gain).gain(k, params), expected, rtol=2e-11)


def test_cassegrain_json_round_trip(tmp_path):
    settings = {"peak_gain": 7.0, "min_off_axis": 1e-5}
    path = tmp_path / "cassegrain.json"
    models.Cassegrain(**settings).to_json(path)

    assert json.loads(path.read_text()) == settings
    loaded = models.Cassegrain.from_json(path)
    assert loaded.peak_gain == settings["peak_gain"]
    assert loaded.min_off_axis == settings["min_off_axis"]


def test_gaussian_half_power_and_steered_boresight():
    peak_gain = 6
    radius, width_scaling = 2.0, 1.5
    beam = models.Gaussian(peak_gain=peak_gain)
    params = models.GaussianParams(ZENITH, ZENITH, c, radius, width_scaling)
    # With a 1 m wavelength, the model's half-power angle is width_scaling / (4 * radius).
    half_angle = width_scaling / (4 * radius)
    eastward = np.array([np.sin(half_angle), 0.0, np.cos(half_angle)])
    northward = np.array([0.0, np.sin(half_angle), np.cos(half_angle)])
    # The beam accepts one unit direction per column.
    k = np.column_stack((ZENITH, eastward, northward))
    assert_allclose(beam.gain(k, params), [peak_gain, peak_gain / 2, peak_gain / 2])

    tilted = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    pointings = np.column_stack((ZENITH, tilted))
    steered = models.GaussianParams(
        pointings,
        np.array([[0, 0], [0, 0], [1, 1]]),
        np.full(2, c),
        np.full(2, radius),
        np.full(2, width_scaling),
    )
    # Projected aperture area scales the peak by the cosine of the steering angle.
    assert_allclose(beam.gain(pointings, steered), peak_gain * (ZENITH @ pointings))


def test_steered_gaussian_matches_aperture_fourier_integral():
    radius = 10.0  # Aperture scale in metres, with a 1 m wavelength.
    theta = np.radians(60.0)
    pointing = np.array([np.sin(theta), 0.0, np.cos(theta)])
    params = models.GaussianParams(pointing, ZENITH, c, radius, 1.0)

    offsets = np.radians(np.array([-4.0, -2.0, 0.0, 2.0, 4.0]))
    in_plane = np.array([np.sin(theta + offsets), np.zeros_like(offsets), np.cos(theta + offsets)])
    across_plane = pointing[:, None] * np.cos(offsets)
    across_plane[1] = np.sin(offsets)
    k = np.column_stack((in_plane, across_plane))

    # Calibrate the Gaussian field taper to the specified broadside half-power angle.
    half_angle = 1 / (4 * radius)
    taper_sigma = np.sqrt(np.log(2)) / (2 * np.pi * np.sin(half_angle))

    def aperture_voltage(offset):
        # The 2D integral separates into two 1D integrals. Integrate in units of taper_sigma.
        def integrand(t):
            return np.exp(-(t**2) / 2) * np.cos(2 * np.pi * taper_sigma * offset * t)

        return quad(integrand, -9, 9)[0] / np.sqrt(2 * np.pi)

    power = [
        (aperture_voltage(east - pointing[0]) * aperture_voltage(north)) ** 2
        for east, north in k[:2].T
    ]
    assert_allclose(models.Gaussian().gain(k, params), np.cos(theta) * np.array(power), atol=1e-12)


def test_rectangular_aperture_nulls_and_gain():
    """Balanis CA (2016) Antenna Theory: Analysis and Design, 4th ed., section 12.5."""
    aperture_width, height = 8.0, 4.0
    x = np.array([0.0, 1 / aperture_width, 0.0])
    y = np.array([0.0, 0.0, 1 / height])
    k = np.array([x, y, np.sqrt(1 - x**2 - y**2)])
    params = models.FiniteCylindricalParabolaParams(ZENITH, c, height, 10.0, aperture_width)
    # At a 1 m wavelength the first nulls are at 1/aperture_width and 1/height.
    peak = 4 * np.pi * aperture_width * height
    beam = models.FiniteCylindricalParabola()
    assert_allclose(beam.normalize(params), peak)
    assert_allclose(beam.gain(k, params), [peak, 0.0, 0.0], atol=1e-12)


def test_phased_aperture_nulls_shift_by_the_applied_phase_gradient():
    width = 8.0
    steering = 0.25
    x = steering + np.array([0.0, 1 / width, -1 / width])
    k = np.array([x, np.zeros_like(x), np.sqrt(1 - x**2)])
    # With zero depth there is no geometric spillover. The model includes cos(phi)**2.
    params = models.PhasedFiniteCylindricalParabolaParams(
        ZENITH, c, 4.0, width, width, steering, 0.0
    )
    peak_gain = 12
    beam = models.PhasedFiniteCylindricalParabola(peak_gain=peak_gain)
    expected = [peak_gain * (1 - steering**2), 0.0, 0.0]
    assert_allclose(beam.gain(k, params), expected, atol=1e-12)


def test_phased_aperture_normalization_uses_illuminated_width():
    beam = models.PhasedFiniteCylindricalParabola()
    wavelength = np.array([1.0, 2.0, 1.5])
    phase = np.arctan(1.0)
    steering = np.array([0.0, phase, -phase])
    count = steering.size
    height, width, aperture_width = 4.0, 8.0, 6.0
    params = models.PhasedFiniteCylindricalParabolaParams(
        pointing=np.repeat(ZENITH[:, None], count, axis=1),
        frequency=c / wavelength,
        height=np.full(count, height),
        width=np.full(count, width),
        aperture_width=np.full(count, aperture_width),
        phase_steering=steering,
        depth=np.array([2.0, 2.0, 8.0]),
    )
    # The feed has 1 m of margin on each side. The three offsets are 0, 2 and 8 m.
    effective_width = np.array([aperture_width, aperture_width - 1, 0.0])
    expected = 4 * np.pi * effective_width * height / wavelength**2
    assert_allclose(beam.normalize(params), expected)

    # At the nominal steering directions, both sinc terms are one.
    z = np.sqrt(1 - steering**2)
    k = np.array([steering, np.zeros_like(steering), z])
    expected_gain = expected * (effective_width / aperture_width) ** 2 * z**2
    assert_allclose(beam.gain(k, params), expected_gain)


@pytest.mark.parametrize(("method", "power"), [("linear", 1), ("cubic_spline", 3)])
def test_measured_pattern_interpolation(method, power):
    angles = np.array([0.0, 10.0, 20.0, 30.0])
    beam = models.MeasuredAzimuthallySymmetric(angles, (angles / 10) ** power, method)
    params = models.MeasuredAzimuthallySymmetricParams(ZENITH)
    query = np.array([0.0, 5.0, 20.0, 25.0, 35.0])
    theta = np.radians(query)
    k = np.array([np.sin(theta), np.zeros_like(theta), np.cos(theta)])
    assert_allclose(beam.gain(k, params)[:-1], (query[:-1] / 10) ** power, atol=1e-12)
    assert np.isnan(beam.gain(k[:, -1], params))
