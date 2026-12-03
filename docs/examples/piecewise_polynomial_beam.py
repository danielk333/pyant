# # Fit a continuous piecewise polynomial to an antenna pattern

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c
from scipy.special import jn_zeros

from pyant import models

# Use a circular aperture as the source pattern, with a 1 m wavelength.
pointing = np.array([0.0, 0.0, 1.0])
radius = 4.0
source = models.Airy()
source_params = models.AiryParams(pointing, c, radius)
angles = np.radians(np.linspace(0.0, 24.0, 1500))
source_gain = source.sph_gain(0.0, np.pi / 2 - angles, source_params)

# Limit the fit to a 45 dB measurement range and give each null its own segment.
floor_db = -45.0
gain_floor = 10 ** (floor_db / 10)
gains_db = 10 * np.log10(np.maximum(source_gain, gain_floor))
nulls = np.arcsin(jn_zeros(1, 2) / (2 * np.pi * radius))
half_window = np.radians(0.6)
breakpoints = np.sort(
    np.r_[angles[0], nulls - half_window, nulls + half_window, angles[-1]]
)
beam = models.PiecewisePolynomial.fit(
    angles, gains_db, breakpoints, degree=[5, 8, 6, 8, 6]
)

# Evaluate between the original sample angles.
query = (angles[:-1] + angles[1:]) / 2
params = models.PolynomialParams(pointing)
fit_gain = beam.sph_gain(0.0, np.pi / 2 - query, params)
reference_gain = source.sph_gain(0.0, np.pi / 2 - query, source_params)
reference_db = 10 * np.log10(np.maximum(reference_gain, gain_floor))
with np.errstate(divide="ignore", invalid="ignore"):
    fit_db = 10 * np.log10(fit_gain)
ratio_db = np.ma.masked_invalid(reference_db - fit_db)

_, axes = plt.subplots(2, 1, figsize=(8, 4), constrained_layout=True, sharex=True)
axes[0].plot(np.degrees(angles), gains_db, label=f"Circular aperture ({floor_db:g} dB floor)")
axes[0].plot(np.degrees(query), fit_db, "--", label="Continuous polynomial fit")
axes[1].plot(np.degrees(query), ratio_db)
axes[1].axhline(0, color="0.75", linewidth=1)
for join in breakpoints[1:-1]:
    axes[0].axvline(np.degrees(join), color="0.75", linewidth=1)
axes[0].set(ylabel="Gain [dB]")
axes[1].set(xlabel="Off-axis angle [deg]", ylabel="Reference / fit [dB]")
axes[0].legend()
plt.show()
