# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # Halfpipe radar

import matplotlib.pyplot as plt
import numpy as np
import spacecoords.spherical as sph

import pyant

beam = pyant.models.FiniteCylindricalParabola()
param = pyant.models.FiniteCylindricalParabolaParams(
    pointing=np.array([0, 0, 1], dtype=np.float64),
    frequency=224.0e6,
    width=120.0,
    height=40.0,
    aperture_width=120.0,
)


# +
fig, (ax1, ax2) = plt.subplots(1, 2)
pyant.plotting.gain_heatmap(
    beam,
    param,
    resolution=300,
    min_elevation=80.0,
    ax=ax1,
)

param.pointing = sph.az_el_point(azimuth=0, elevation=30, degrees=True)
pyant.plotting.gain_heatmap(
    beam,
    param,
    resolution=300,
    min_elevation=80.0,
    label=" - pointed 30 deg elevation",
    ax=ax2,
)

# +
pyant.plotting.gain_heatmap_polar(
    beam,
    param,
    min_elevation=80.0,
    resolution=501,
    cbar_min=0.0,
)

plt.show()
