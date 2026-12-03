import math

import numpy as np
import spacecoords.spherical as sph
from scipy.optimize import brentq

from ..models import Array


def equidistant_archimedian_spiral(
    antenna_num: int,
    arc_separation: float,
    range_coefficient: float,
    array_kwargs: dict | None = None,
) -> Array:
    """Place antennas at equal arc lengths along an Archimedean spiral.

    Parameters
    ----------
    antenna_num
        Number of antennas, starting at the origin.
    arc_separation
        Nonnegative distance along the spiral between consecutive antennas.
    range_coefficient
        Nonzero radial growth per radian. A negative value rotates the spiral by pi.
    array_kwargs
        Additional keyword arguments for the array model.

    The spacing, radial growth, and output coordinates use the same length unit.
    Use metres when calculating gain with frequency in Hz.
    """
    if not math.isfinite(arc_separation) or arc_separation < 0:
        raise ValueError("arc_separation must be finite and nonnegative")
    if not math.isfinite(range_coefficient) or range_coefficient == 0:
        raise ValueError("range_coefficient must be finite and nonzero")

    def arc_length_residual(theta: float, target: float) -> float:
        # Integrate the unit spiral speed sqrt(1 + theta**2).
        # https://math.stackexchange.com/questions/1371668
        return (theta * math.hypot(1, theta) + math.asinh(theta)) / 2 - target

    unit_spacing = arc_separation / abs(range_coefficient)
    antennas_ang = np.zeros((3, antenna_num))
    if unit_spacing > 0:
        for ind in range(1, antenna_num):
            target = ind * unit_spacing
            # Arc length grows at least as fast as theta and theta**2 / 2.
            upper = min(target, 2 * math.sqrt(target))
            antennas_ang[0, ind] = brentq(
                arc_length_residual, 0, upper, args=(target,), xtol=np.finfo(float).tiny
            )
    antennas_ang[2, :] = range_coefficient * antennas_ang[0, :]

    antennas = sph.sph_to_cart(antennas_ang, degrees=False)
    antennas = antennas.reshape((3, 1, antenna_num))

    if array_kwargs is None:
        array_kwargs = {}

    return Array(antennas=antennas, **array_kwargs)


def circular_array(
    array_radius: float,
    antenna_spacing: float,
    array_kwargs: dict | None = None,
) -> Array:
    xmat, ymat = np.meshgrid(
        np.arange(-array_radius, array_radius + antenna_spacing, antenna_spacing)
        + antenna_spacing * 0.5,
        np.arange(-array_radius, array_radius + antenna_spacing, antenna_spacing)
        + antenna_spacing * 0.5,
    )
    xmat = xmat.reshape((xmat.size,))
    ymat = ymat.reshape((ymat.size,))
    filt = xmat**2 + ymat**2 <= array_radius**2
    xmat = xmat[filt]
    ymat = ymat[filt]
    antenna_num = len(xmat)
    antennas = np.stack([xmat, ymat, np.zeros_like(ymat)], axis=0)
    antennas = antennas.reshape((3, antenna_num, 1))

    if array_kwargs is None:
        array_kwargs = {}

    return Array(antennas=antennas, **array_kwargs)
