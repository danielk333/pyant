from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .types import NDArray_3xN, NDArray_N, P

if TYPE_CHECKING:
    from .beam import Beam


def _sample_directions(num: int, seed: int | None, min_z: float) -> NDArray_3xN:
    rng = np.random.default_rng(seed)
    # With zenith angle theta and z = cos(theta), dOmega = |dz| d(azimuth).
    z = rng.uniform(min_z, 1, num)
    azimuth = rng.uniform(0, 2 * np.pi, num)
    horizontal = np.sqrt(1 - z**2)
    return np.array([horizontal * np.sin(azimuth), horizontal * np.cos(azimuth), z])


def monte_carlo_sample_gain(
    beam: Beam[P], parameters: P, num: int, seed: int | None = None, vectorized: bool = True
) -> tuple[NDArray_N | float, NDArray_3xN]:
    """Sample gain uniformly per unit solid angle on the upper hemisphere."""
    k = _sample_directions(num, seed, min_z=0)

    if vectorized:
        G = beam.gain(k, parameters)
    else:
        G = np.array([beam.gain(direction, parameters) for direction in k.T])

    return G, k


def monte_carlo_integrate_gain_hemisphere(
    beam: Beam[P], parameters: P, num: int, seed: int | None = None, vectorized: bool = True
) -> float:
    """Integrate gain over the 2*pi steradians of the upper hemisphere."""
    G, _ = monte_carlo_sample_gain(beam, parameters, num, seed=seed, vectorized=vectorized)
    return float(2 * np.pi * np.mean(G))


def monte_carlo_gain_normalization(
    beam: Beam[P],
    parameters: P,
    num: int = 100_000,
    seed: int | None = 0,
    upper_hemisphere_only: bool = False,
) -> NDArray_N | float:
    """Estimate the multiplier that converts the evaluated gain to directivity.

    The multiplier is 4*pi divided by the gain integral over solid angle.
    Set upper_hemisphere_only for a pattern with zero gain below the horizon.
    Each parameter set uses the same sampled directions.

    See Balanis CA (2016) Antenna Theory: Analysis and Design, 4th ed.,
    section 2.6. Wiley.
    """
    if num <= 0:
        raise ValueError("num must be positive")
    directions = _sample_directions(num, seed, min_z=0 if upper_hemisphere_only else -1)
    sphere_fraction = 0.5 if upper_hemisphere_only else 1.0

    def scale(params: P) -> float:
        gain = beam.gain(directions, params)
        if np.any(~np.isfinite(gain)) or np.any(gain < 0):
            raise ValueError(
                "Normalization requires finite nonnegative gain over the sampled domain"
            )
        mean = float(np.mean(gain))
        if mean == 0:
            raise ValueError("Normalization requires positive mean gain")
        return 1 / (sphere_fraction * mean)

    size = parameters.size()
    if size is None:
        return scale(parameters)
    return np.array(
        [
            scale(
                replace(
                    parameters, **{key: getattr(parameters, key)[..., i] for key in parameters.keys}
                )
            )
            for i in range(size)
        ]
    )
