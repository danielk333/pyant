import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from pyant import models, plotting

plt = pytest.importorskip("matplotlib.pyplot")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_gain_heatmap_masks_grid_and_draws_requested_radius():
    min_elevation = 60
    _, ax, mesh = plotting.gain_heatmap(
        models.Isotropic(),
        models.IsotropicParams(),
        resolution=9,
        min_elevation=min_elevation,
    )
    gains = np.ma.asarray(mesh.get_array()).reshape(9, 9)
    assert gains.mask[0, 0]
    assert_allclose(gains.compressed(), 0.0)
    x, y = ax.lines[1].get_data()
    assert_allclose(np.hypot(x, y), np.cos(np.radians(min_elevation)))


@pytest.mark.parametrize("plot", ["gain_heatmap", "gain_surface", "gain_heatmap_polar"])
def test_plots_reject_vectorized_parameters(plot):
    params = models.AiryParams(
        np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]]), np.full(2, c), np.ones(2)
    )
    with pytest.raises(ValueError, match="scalar parameters"):
        getattr(plotting, plot)(models.Airy(), params, resolution=5)


def test_polar_heatmap_masks_below_horizon():
    angles = np.array([0.0, 90.0, 180.0])
    params = models.MeasuredAzimuthallySymmetricParams(np.array([0.0, 1.0, 0.0]))
    constant_gain = 10.0
    beam = models.MeasuredAzimuthallySymmetric(angles, np.full(angles.size, constant_gain))
    resolution, min_elevation = 8, 50.0
    _, ax, mesh = plotting.gain_heatmap_polar(
        beam,
        params,
        resolution=resolution,
        min_elevation=min_elevation,
    )

    gains = np.ma.asarray(mesh.get_array()).reshape(resolution, resolution)
    # With the plot centered on the horizon, half of the cells are below it.
    assert np.count_nonzero(gains.mask) == gains.size // 2
    assert_allclose(gains.compressed(), 10 * np.log10(constant_gain))
    assert_allclose(ax.get_ylim(), [0.0, 90.0 - min_elevation])


def test_polarization_heatmap_uses_unit_power_input():
    pointing = np.array([0.0, 0.0, 1.0])
    beam = models.Array(np.zeros((3, 1, 1)))
    params = models.ArrayParams(pointing, c, beam.polarization)
    _, _, mesh = plotting.polarization_heatmap(beam, params, pointing, resolution=5)

    gain_db = np.ma.asarray(mesh.get_array()).reshape(5, 5)
    # A quarter-cycle phase difference matches the circular receiver at unit gain.
    assert_allclose(gain_db[0, 1], 0.0, atol=1e-13)
    # Equal phases give linear polarization and half the matched power.
    assert_allclose(gain_db[0, 0], 10 * np.log10(0.5))


@pytest.mark.parametrize("mode", ["abs", "dba"])
def test_hemisphere_plot_processes_complex_voltage(mode):
    def voltage(k, real, imag):
        return np.full(k.shape[1], real + 1j * imag)

    sample_voltage = 3 + 4j
    magnitude = abs(sample_voltage)
    expected = 20 * np.log10(magnitude) if mode == "dba" else magnitude
    east = 0.3
    _, _, mesh = plotting.hemisphere_plot(
        voltage,
        "pcolormesh",
        mode,
        f_args=[sample_voltage.real],
        f_kw={"imag": sample_voltage.imag},
        resolution=5,
        centered=np.array([east, 0.0, np.sqrt(1 - east**2)]),
    )
    assert_allclose(np.ma.asarray(mesh.get_array()).compressed(), expected)
