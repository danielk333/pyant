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

# # Gaussian planar array gain

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import spacecoords.spherical as sph

import pyant

# +
# # Steering a Gaussian-tapered aperture
#
# Write the aperture normal as $\mathbf{n}$, the steering direction as $\mathbf{p}$,
# and the look direction as $\mathbf{k}$. At an antenna position $\mathbf{r}$ the
# residual phase is $2\pi\,\mathbf{r}\cdot(\mathbf{k}-\mathbf{p})/\lambda$.
# Since the antenna positions lie in the aperture plane, only the projection
# of $\mathbf{k}-\mathbf{p}$ onto that plane enters the Fourier transform
# of the taper. See Balanis (2016), sections 6.10 and 12.9.
#
# A coordinate frame perpendicular to the steering vector is useful for
# plotting angular cuts. The physical aperture stays fixed as the beam is
# steered. For small angular offsets, the aperture-plane offset
# grows as $\cos\theta$ times the angular offset in the steering plane, where
# $\theta$ is the steering angle from the normal. This broadens the in-plane
# cut by roughly $1/\cos\theta$. Across the steering plane, the first-order
# beamwidth stays the same. The peak power gain scales with $\cos\theta$ in
# the projected-area approximation.

beam = pyant.models.Gaussian(
    peak_gain=10**4.81,
)
param = pyant.models.GaussianParams(
    pointing=np.array([0, 0, 1], dtype=np.float64),
    normal_pointing=np.array([0, 0, 1], dtype=np.float64),
    frequency=46.5e6,
    radius=100.0,
    beam_width_scaling=1,
)

# +
# # Compare two angular cuts through a beam steered 60 degrees from zenith
scan_deg = 60.0
scan = np.radians(scan_deg)
pointing = np.array([0.0, np.sin(scan), np.cos(scan)])
steered = replace(param, pointing=pointing)
offset_deg = np.linspace(-4.0, 4.0, 401)
offset = np.radians(offset_deg)

# Steering is toward north. The second cut departs from the beam toward east.
in_plane = np.array([np.zeros_like(offset), np.sin(scan + offset), np.cos(scan + offset)])
across_plane = pointing[:, None] * np.cos(offset)
across_plane[0] = np.sin(offset)
broadside = np.array([np.sin(offset), np.zeros_like(offset), np.cos(offset)])

fig, ax = plt.subplots()
for directions, params, label in [
    (broadside, param, "Broadside"),
    (in_plane, steered, "In the steering plane"),
    (across_plane, steered, "Across the steering plane"),
]:
    relative_gain = beam.gain(directions, params) / beam.gain(params.pointing, params)
    ax.plot(offset_deg, relative_gain, label=label)
ax.axhline(0.5, color="0.5", linestyle="--")
ax.set_xlabel("Angle from boresight [deg]")
ax.set_ylabel("Power gain relative to boresight")
ax.set_title(f"Gaussian taper steered {scan_deg:g} deg from zenith")
ax.legend()

# +
# # Plot the gain pattern in zenith for two different planar tilts
fig, (ax1, ax2) = plt.subplots(1, 2)
pyant.plotting.gain_heatmap(
    beam,
    param,
    resolution=301,
    min_elevation=80.0,
    ax=ax1,
    cbar_min=0,
    cbar_max=np.log10(beam.peak_gain) * 10,
)
ax1.set_title("Plane normal-elevation = 90 deg")

off_axis = 50
param.normal_pointing = sph.sph_to_cart(np.array([0.0, 90.0 - off_axis, 1.0]), degrees=True)

pyant.plotting.gain_heatmap(
    beam,
    param,
    resolution=301,
    min_elevation=80.0,
    ax=ax2,
    cbar_min=0,
    cbar_max=np.log10(beam.peak_gain) * 10,
)
ax2.set_title(f"Plane normal tilted {off_axis} deg from zenith")


# +
# # Plot the gain 1 degree off bore-sight as a function of frequency and radius
# This is an example of setting up a larger vectorized calculation using `pyant`
# and then evaluating that calculation and formatting it back to its intended
# shape and parameter space

num = 100
tnum = num**2
freq = np.linspace(50e6, 900e6, num)
radius = np.linspace(23, 100, num)
fmat, rmat = np.meshgrid(freq, radius)
p = np.zeros((3, tnum), dtype=np.float64)
p[2, :] = 1

param_vec = pyant.models.GaussianParams(
    pointing=p,
    normal_pointing=p,
    frequency=fmat.reshape((tnum,)),
    radius=rmat.reshape((tnum,)),
    beam_width_scaling=np.ones((tnum,), dtype=np.float64),
)

k_in = sph.sph_to_cart(np.array([0, 89.0, 1]), degrees=True)

g = beam.gain(k_in, param_vec)

fig, ax = plt.subplots()
pm = ax.pcolormesh(fmat * 1e-6, rmat, 10 * np.log10(g.reshape(fmat.shape)))  # type: ignore
ax.set_xlabel("Frequency [MHz]")
ax.set_ylabel("Radius [m]")
ax.set_title("1-degree off bore-sight gain")
cb = fig.colorbar(pm, ax=ax)
cb.set_label("Gain [dB]")

plt.show()
