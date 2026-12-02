#!/usr/bin/env python
import numpy as np


def monte_carlo_sample_gain(beam, parameters, num, seed=None, vectorized=True):
    """Sample gain uniformly per unit solid angle on the upper hemisphere."""
    rng = np.random.default_rng(seed)
    # With zenith angle theta and z = cos(theta), dOmega = |dz| d(azimuth).
    z = rng.uniform(0, 1, num)
    azimuth = rng.uniform(0, 2 * np.pi, num)
    horizontal = np.sqrt(1 - z**2)
    k = np.array([horizontal * np.sin(azimuth), horizontal * np.cos(azimuth), z])

    if vectorized:
        G = beam.gain(k, parameters)
    else:
        G = np.array([beam.gain(direction, parameters) for direction in k.T])

    return G, k


def monte_carlo_integrate_gain_hemisphere(beam, parameters, num, seed=None, vectorized=True):
    """Integrate gain over the 2*pi steradians of the upper hemisphere."""
    G, _ = monte_carlo_sample_gain(beam, parameters, num, seed=seed, vectorized=vectorized)
    return 2 * np.pi * np.mean(G)
