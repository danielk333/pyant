import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from pyant import Beam, models

ZENITH = np.array([0.0, 0.0, 1.0])


class AsymmetricBeam(Beam):
    def gain(self, k, parameters):
        return 2 + k[0] + 3 * k[1]


@pytest.mark.parametrize("method", ["linear", "bivariate_spline"])
def test_interpolation_grid_axes_copy_and_load(method, tmp_path):
    beam = models.Interpolated()
    source = AsymmetricBeam()
    params = models.InterpolatedParams()
    resolution = 9
    min_elevation = 60
    beam.generate_interpolation(
        source,
        params,
        interpolation_method=method,
        resolution=resolution,
        min_elevation=min_elevation,
    )
    # Select distinct x and y grid nodes inside the sampled disk to detect a swapped axis.
    extent = np.cos(np.radians(min_elevation))
    grid = np.linspace(-extent, extent, resolution)
    x, y = grid[[5, 6]], grid[[6, 3]]
    k = np.array([x, y, np.sqrt(1 - x**2 - y**2)])
    expected = source.gain(k, params)

    path = tmp_path / "interpolation.npy"
    beam.save(path)
    loaded = models.Interpolated()
    loaded.load(path)
    for interpolation in (beam, beam.copy(), loaded):
        assert_allclose(interpolation.gain(k, params), expected)
        assert_allclose(interpolation.gain(k[:, 1], params), expected[1])


def test_interpolation_rejects_vectorized_source_parameters():
    airy_params = models.AiryParams(np.tile(ZENITH[:, None], (1, 2)), np.full(2, c), np.ones(2))
    with pytest.raises(ValueError, match="scalar parameters"):
        models.Interpolated().generate_interpolation(models.Airy(), airy_params, resolution=9)
    array = models.Array(np.zeros((3, 2)))
    array_params = models.ArrayParams(
        airy_params.pointing,
        airy_params.frequency,
        np.tile(array.polarization[:, None], (1, 2)),
    )
    with pytest.raises(ValueError, match="scalar parameters"):
        models.InterpolatedArray().generate_interpolation(array, array_params, resolution=(9, 9))


@pytest.mark.parametrize("interpolated_dims", [2, 3])
def test_interpolated_array_matches_power_and_complex_channel_signals(interpolated_dims, tmp_path):
    # Use a nonplanar array, unequal Jones weights, and nonunit gain scaling.
    antennas = [np.zeros((3, 1)), np.array([[0.5], [0.0], [0.25]])]
    receive = np.array([np.sqrt(3), 1j]) / 2
    incoming = np.array([1.0, 1.0]) / np.sqrt(2)

    def antenna_element(k, polarization):
        # Give the first Jones component a direction-dependent phase.
        return np.stack((k[2] * np.exp(1j * k[0]), k[2]))

    source = models.Array(
        antennas, antenna_element=antenna_element, polarization=receive, scaling_factor=4
    )
    source_params = models.ArrayParams(ZENITH, c, incoming)
    interpolation = models.InterpolatedArray()
    grid_size = 21
    interpolation.generate_interpolation(
        source,
        source_params,
        interpolate_channels=[1],
        resolution=(grid_size,) * interpolated_dims,
    )
    if interpolated_dims == 2:
        # The fixed-pointing grid spans [-1, 1]. Sample boresight and three steps east.
        x = np.array([0.0, 3 * 2 / (grid_size - 1)])
        k = np.array([x, np.zeros_like(x), np.sqrt(1 - x**2)])
        p = ZENITH
    else:
        # The unit pointing (0, 3/5, 4/5) gives an offset (0, -0.6, 0.2)
        # from zenith. Each component is a multiple of the 3D grid spacing of 0.2.
        k = ZENITH
        p = np.column_stack((ZENITH, np.array([0, 3, 4]) / 5))
        source_params = models.ArrayParams(
            p,
            np.full(2, c),
            np.tile(incoming[:, None], (1, 2)),
        )
    params = models.InterpolatedArrayParams(p)

    path = tmp_path / "array.npz"
    interpolation.save(path)
    loaded = models.InterpolatedArray()
    loaded.load(path)
    expected_gain = source.gain(k, source_params)
    expected_channel = source.channel_signals(k, source_params)[1]
    for beam in (interpolation, interpolation.copy(), loaded):
        assert_allclose(beam.gain(k, params), expected_gain)
        channel0, channel1 = beam.channel_signals(k, params)
        assert np.all(np.isnan(channel0))
        assert_allclose(channel1, expected_channel)
        assert_allclose(beam.channel_signals(k, params, channels=[1]), [expected_channel])


@pytest.mark.parametrize(
    ("resolution", "peak_error_fraction"),
    # The coarser 3D grid gets a larger error tolerance
    [((81, 61), 0.005), ((101, 51, 51), 0.015)],
    ids=["2d-fixed-pointing", "3d-steered"],
)
def test_interpolated_array_reproduces_off_grid_power_and_baseline_phase(
    resolution, peak_error_fraction
):
    baseline = np.array([1.5, 0.27, 0.47])
    source = models.Array([np.zeros((3, 1)), baseline[:, None]])
    px, py = 0.137, -0.073
    pointing = np.array([px, py, np.sqrt(1 - px**2 - py**2)])
    source_params = models.ArrayParams(pointing, c, source.polarization)
    # The 3D table can be evaluated at a different pointing from the one used to build it.
    grid_params = (
        source_params
        if len(resolution) == 2
        else models.ArrayParams(ZENITH, c, source.polarization)
    )
    interp = models.InterpolatedArray()
    interp.generate_interpolation(
        source, grid_params, min_elevation=40, resolution=resolution, interpolate_channels=[0, 1]
    )

    # An off-grid cut through the main lobe, nulls, and sidelobes.
    x = np.linspace(-0.647, 0.653, 83)
    y = 0.173 + 0.21 * x
    z = np.sqrt(1 - x**2 - y**2)
    k = np.array([x, y, z])
    # At one metre wavelength, the normalized two-element power factor is 2*cos(phase/2)**2.
    half_phase = np.pi * (baseline @ (k - pointing[:, None]))
    expected = 2 * z**2 * np.cos(half_phase) ** 2
    direct = source.gain(k, source_params)
    assert_allclose(direct, expected, rtol=0, atol=1e-12)

    params = models.InterpolatedArrayParams(pointing)
    gain = interp.gain(k, params)
    # Use a fraction of the ideal peak gain so the error also has meaning near nulls.
    assert_allclose(gain, direct, rtol=0, atol=2 * peak_error_fraction)

    channel1, channel0 = interp.channel_signals(k, params, channels=[1, 0])
    # Remove the analytic baseline phase before comparing so phase wraps are immaterial.
    cross_response = channel1 * channel0.conj()
    phase_error = np.angle(cross_response * np.exp(-2j * half_phase))
    assert_allclose(phase_error, 0, atol=np.radians(0.5))


@pytest.mark.parametrize("dimensions", [2, 3])
def test_interpolated_channel_phase_at_cell_interiors_on_a_long_baseline(dimensions):
    baseline = np.array([25.0, -12.0, 9.0])
    half_spacing = 0.3  # The second channel is a symmetric two-element array.
    offset = np.array([half_spacing, 0.0, 0.0])
    source = models.Array(
        [np.zeros((3, 1)), np.column_stack((baseline - offset, baseline + offset))]
    )
    source_params = models.ArrayParams(ZENITH, c, source.polarization)  # 1 m wavelength.
    resolution = 31
    min_elevation = 60.0
    interp = models.InterpolatedArray()
    interp.generate_interpolation(
        source, source_params, min_elevation, [0, 1], (resolution,) * dimensions
    )

    extent = np.cos(np.radians(min_elevation))
    edges = np.linspace(-extent, extent, resolution)
    centers = (edges[:-1] + edges[1:]) / 2
    # These are 2D cell centers, and their x coordinates fall between 3D grid nodes too.
    x, y = centers[[5, 10, 16, 24]], centers[[12, 11, 15, 20]]
    z = np.sqrt(1 - x**2 - y**2)
    k = np.array([x, y, z])
    v0, v1 = interp.channel_signals(k, models.InterpolatedArrayParams(ZENITH))
    cross_response = v1 * v0.conj()
    # The two symmetric elements give a real cosine response around the baseline center.
    baseline_phase = 2 * np.pi * (baseline @ (k - ZENITH[:, None]))
    expected_magnitude = 2 * z**2 * np.cos(2 * np.pi * half_spacing * x)
    assert_allclose(np.angle(cross_response * np.exp(-1j * baseline_phase)), 0, atol=1e-10)
    assert_allclose(np.abs(cross_response), expected_magnitude, atol=0.02)
