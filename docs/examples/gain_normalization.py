# # Estimate directivity using Monte Carlo integration

import numpy as np
from scipy.constants import c

from pyant import models, statistics

# The element power is cos(zenith_angle)**2. Treat it as radiating only above
# the horizon to illustrate normalization for a model with a backing plane.
beam = models.Array(np.zeros((3, 1, 1)))
params = models.ArrayParams(np.array([0.0, 0.0, 1.0]), c, beam.polarization)
factor = statistics.monte_carlo_gain_normalization(beam, params, upper_hemisphere_only=True)
integral = statistics.monte_carlo_integrate_gain_hemisphere(beam, params, 100_000, seed=1)
print("Estimated zenith directivity", factor * beam.gain(params.pointing, params))
print("Normalized integral", factor * integral)
print("Expected", 4 * np.pi)
