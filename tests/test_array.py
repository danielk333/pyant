"""Test Array."""

import numpy as np
import scipy.constants as consts
from numpy.testing import assert_allclose

import pyant


def test_peak_gain():
    wavelength = 1.0
    antenna_count = 8
    antennas = np.zeros((3, antenna_count, 1))
    antennas[0, :, 0] = np.arange(antenna_count) * wavelength / 2
    beam = pyant.models.Array(antennas)
    params = pyant.models.ArrayParams(
        pointing=np.array([0.0, 0.0, 1.0]),
        frequency=consts.c / wavelength,
        polarization=beam.polarization.copy(),
    )

    # At boresight, all voltages add in phase. The power is then divided by the count.
    assert_allclose(beam.gain(params.pointing, params), antenna_count)


def test_array_copy_keeps_element_callback_and_copies_positions():
    class Element:
        def __call__(self, k, polarization):
            return np.stack((k[2], k[2]))

    beam = pyant.models.Array(np.zeros((3, 2, 1)), antenna_element=Element())
    cloned = beam.copy()
    assert cloned.antenna_element is beam.antenna_element
    cloned.antennas[0, 0, 0] = 3
    assert_allclose(beam.antennas, 0)


def test_two_element_array_factor():
    """Balanis CA (2016) Antenna Theory: Analysis and Design, 4th ed., section 6.2."""
    antennas = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    scaling = 3
    beam = pyant.models.Array(antennas, scaling_factor=scaling)
    params = pyant.models.ArrayParams(np.array([0.0, 0.0, 1.0]), consts.c, beam.polarization)
    x = np.array([0.0, 0.25, 0.5])
    z = np.sqrt(1 - x**2)
    k = np.array([x, np.zeros_like(x), z])
    # Equal in-phase elements one wavelength apart give a 2*cos(pi*x) field factor.
    expected = scaling * 2 * (z * np.cos(np.pi * x)) ** 2
    assert_allclose(beam.gain(k, params), expected, atol=1e-14)
    assert_allclose(beam.copy().gain(k, params), expected, atol=1e-14)
    expected_voltage = z[1] * (1 + np.exp(2j * np.pi * x[1]))
    assert_allclose(beam.channel_signals(k[:, 1], params), [expected_voltage])


def test_array_coupling_includes_unrequested_input_channels():
    channel_counts = [1, 2]
    antennas = [np.zeros((3, count)) for count in channel_counts]
    coupling = np.array([[1, 0.5], [0.25j, 1]])
    beam = pyant.models.Array(antennas, mutual_coupling_matrix=coupling)
    pointing = np.array([0.0, 0.0, 1.0])
    params = pyant.models.ArrayParams(pointing, consts.c, beam.polarization)

    # Each antenna contributes one unit of voltage at boresight before coupling.
    expected = coupling @ channel_counts
    antenna_count = sum(channel_counts)
    assert beam.antenna_number == antenna_count
    assert_allclose(beam.channel_signals(pointing, params), expected)
    assert_allclose(
        beam.signals(pointing, params, channels=[1]), expected[1] * params.polarization[None]
    )
    assert_allclose(beam.gain(pointing, params), abs(expected.sum()) ** 2 / antenna_count)


def test_array_empty_direction_batch():
    beam = pyant.models.Array(np.zeros((3, 2, 3)))
    params = pyant.models.ArrayParams(np.array([0.0, 0.0, 1.0]), consts.c, beam.polarization)
    k = np.empty((3, 0))
    assert beam.signals(k, params, channels=[2, 0]).shape == (2, 2, 0)
    assert beam.channel_signals(k, params).shape == (3, 0)
    assert beam.gain(k, params).shape == (0,)
