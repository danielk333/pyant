# # Axisymmetric polynomial beam

import numpy as np

from pyant import models

# The field is 1 + cos(theta), where theta is the angle from the axis.
beam = models.Polynomial(coefficients=np.array([1.0, 1.0]))
params = models.PolynomialParams(pointing=np.array([0.0, 0.0, 1.0]))
elevation = np.array([90.0, 0.0, -90.0])
gain = beam.sph_gain(0.0, elevation, params, degrees=True)
print("Elevation [deg]", elevation)
print("Relative power gain", gain)
print("Directivity", beam.normalize(params) * gain)
