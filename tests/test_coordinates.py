from itertools import pairwise

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from pyant import Beam, beams, models, utils
from pyant.types import SizeError


class NorthGain(Beam):
    def gain(self, k, parameters):
        return k[1] ** 2


def test_spherical_gain_uses_azimuth_east_of_north():
    beam = NorthGain()
    azimuth = np.array([0.0, 90.0, 180.0])
    elevation = 30.0
    params = models.IsotropicParams()
    north_gain = np.cos(np.radians(elevation)) ** 2
    expected = [north_gain, 0.0, north_gain]  # The eastward ray has zero north component.
    assert_allclose(beam.sph_gain(azimuth, elevation, params, degrees=True), expected, atol=1e-14)
    assert_allclose(beam.sph_gain(0.0, np.radians(elevation), params), north_gain)


def test_gain_rejects_scalar_direction_array():
    with pytest.raises(SizeError, match="k vector shape"):
        models.Isotropic().gain(np.array(1.0), models.IsotropicParams())


def test_tilted_boresight_basis_and_paired_pointings():
    # Offsets are along local right and toward the horizon in the boresight plane.
    az, el = np.radians(np.array([[32.0, -56.0], [25.0, 57.0]]))
    pointing = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    right = np.array([np.cos(az), -np.sin(az), np.zeros_like(az)])
    down = np.array([np.sin(az) * np.sin(el), np.cos(az) * np.sin(el), -np.cos(el)])
    x = np.array([0.22, -0.41])
    y = np.array([-0.17, 0.33])
    local = right * x + down * y + pointing * np.sqrt(1 - x**2 - y**2)
    theta, phi = np.arcsin(y), np.arcsin(x)
    params = models.InterpolatedArrayParams(pointing)

    assert_allclose(utils.local_to_pointing(2 * local, params), [theta, phi])
    assert_allclose(utils.pointing_to_local(theta, phi, params), local)
    assert_allclose(utils.pointing_to_local(0.0, 0.0, params), pointing)

    scalar_params = models.InterpolatedArrayParams(pointing[:, 0])
    assert_allclose(utils.pointing_to_local(theta[0], phi[0], scalar_params), local[:, 0])
    assert_allclose(utils.local_to_pointing(local[:, 0], scalar_params), [theta[0], phi[0]])
    with pytest.raises(SizeError):
        utils.pointing_to_local(np.zeros(3), 0.0, params)


def test_circular_array_clips_square_lattice_to_radius():
    beam = beams.circular_array(array_radius=1, antenna_spacing=1)
    positions = beam.antennas[:, :, 0]
    actual = sorted(map(tuple, positions.T))
    # The offset lattice has four points at radius sqrt(0.5). The next ring is outside 1 m.
    expected = [(-0.5, -0.5, 0.0), (-0.5, 0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0)]
    assert_allclose(actual, expected)


@pytest.mark.parametrize("length_scale", [1.0, 100.0], ids=["metres", "centimetres"])
def test_archimedean_spiral_uses_equal_arc_lengths(length_scale):
    antenna_count = 30
    spacing = 2.0 * length_scale
    radial_growth = 1.25 * length_scale
    beam = beams.equidistant_archimedian_spiral(antenna_count, spacing, radial_growth)
    east, north, up = beam.antennas[:, 0, :]
    assert_allclose(up, 0.0)
    assert_allclose(beam.antennas[:, 0, 0], 0.0)
    # Recover the unwrapped angle from the actual antenna positions.
    theta = np.unwrap(np.arctan2(east, north))
    assert_allclose(np.hypot(east, north), radial_growth * theta)
    # Numerically integrate the speed along each interval as an independent reference.
    lengths = [
        quad(lambda angle: np.hypot(radial_growth, radial_growth * angle), lower, upper)[0]
        for lower, upper in pairwise(theta)
    ]
    assert_allclose(lengths, np.full(antenna_count - 1, spacing), rtol=1e-12)
