# # Spherical harmonic beam

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import j1

import pyant

# Expand the signed field of a uniformly illuminated circular aperture.
# The circular-aperture field is 2*J1(u)/u (Balanis, 4th ed., section 12.6).
radius_wavelengths = 4.0
max_degree = 32
mu, weights = leggauss(2 * (max_degree + 1))
u = 2 * np.pi * radius_wavelengths * np.sqrt(1 - mu**2)
field = 2 * j1(u) / u

# The pattern is axisymmetric, so only order-zero harmonics contribute.
# Project the field onto Y_l0 = sqrt((2*l+1)/(4*pi))*P_l(mu).
degrees = np.arange(max_degree + 1)
normalization = np.sqrt((2 * degrees + 1) / (4 * np.pi))
coefficients = 2 * np.pi * normalization * (legvander(mu, max_degree).T @ (weights * field))
beam = pyant.models.HarmonicSeries({(ell, 0): value for ell, value in enumerate(coefficients)})

# Tilt the expansion's zenith 30 degrees toward +x.
tilt_deg = 30.0
tilt = np.radians(tilt_deg)
pointing = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
params = pyant.models.HarmonicSeriesParams(pointing=pointing)
peak_db = 10 * np.log10(beam.gain(pointing, params))
display_floor = -45.0

_, (ax_map, ax_cut) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
min_elevation = 65.0
extent = np.cos(np.radians(min_elevation))

pyant.plotting.gain_heatmap(
    beam,
    params,
    ax=ax_map,
    resolution=301,
    min_elevation=min_elevation,
    cbar_min=peak_db + display_floor,
    cbar_max=peak_db,
)
ax_map.set_xlim(pointing[0] - extent, pointing[0] + extent)
ax_map.set_ylim(-extent, extent)
ax_map.set_title("Circular aperture steered 30 deg east")

offset = np.linspace(-25.0, 25.0, 1001)
gain = beam.sph_gain(90.0, 90.0 - tilt_deg - offset, params, degrees=True)
with np.errstate(divide="ignore"):
    relative_db = 10 * np.log10(gain) - peak_db
ax_cut.plot(offset, relative_db)
ax_cut.set(
    xlabel="Angle from boresight [deg]", ylabel="Relative gain [dB]", ylim=(display_floor, 1)
)
ax_cut.set_title("Cut through the steering plane")
ax_cut.grid(True)
plt.show()
