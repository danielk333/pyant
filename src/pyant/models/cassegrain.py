#!/usr/bin/env python

from dataclasses import dataclass
import json
from pathlib import Path
from typing import ClassVar, Type, TypeVar
import numpy as np
import scipy.special
import spacecoords.linalg as linalg

from ..beam import Beam, get_and_validate_k_shape
from ..types import NDArray_3, NDArray_3xN, NDArray_N, Parameters

T = TypeVar("T", bound="Cassegrain")


def calculate_cassegrain_AB(
    theta: NDArray_N | float, lam: NDArray_N | float, a0: NDArray_N | float, a1: NDArray_N | float
):
    """Return the factors of the annular-aperture pattern for diameters a0 and a1."""
    scale = lam / (np.pi * np.sin(theta))
    A = (scale / (a0**2 - a1**2)) ** 2
    ba0 = a0 * scipy.special.j1(a0 / scale)
    ba1 = a1 * scipy.special.j1(a1 / scale)
    B = (ba0 - ba1) ** 2

    return A, B


@dataclass
class CassegrainParams(Parameters):
    """
    Parameters
    ----------
    pointing
        Pointing direction of the boresight
    frequency
        Frequency of the radar
    outer_radius
        Radius of main reflector
    inner_radius
        Radius of sub reflector
    """

    pointing: NDArray_3xN | NDArray_3
    frequency: NDArray_N | float
    outer_radius: NDArray_N | float
    inner_radius: NDArray_N | float

    pointing_shape: ClassVar[tuple[int, ...]] = (3,)
    frequency_shape: ClassVar[None] = None
    outer_radius_shape: ClassVar[None] = None
    inner_radius_shape: ClassVar[None] = None


class Cassegrain(Beam[CassegrainParams]):
    """Cassegrain gain model of a radar dish.

    Parameters
    ----------
    peak_gain
        Peak gain (linear scale) in the pointing direction.
    min_off_axis
        Minimum off axis angle where we instead use the limit value

    Notes
    -----
    Power gain
        This model defines power gain, not E-field gain
    Derivation
        The field of a uniformly illuminated annulus is the field of the
        outer circular aperture minus that of the blocked inner disk [^1][^2].
        The power gain follows by normalizing the field at boresight and
        squaring its magnitude.
        The model applies on the forward side of the aperture. Real Cassegrain
        patterns also depend on illumination taper and feed geometry [^2].

    [^1]: Balanis CA (2016) Antenna Theory: Analysis and Design, 4th ed.,
        sections 12.6 and 12.9. Wiley.
        https://www.wiley.com/en-us/antenna-theory-analysis-and-design-4th-edition-p-9781118642061
    [^2]: Hannan PW (1961) Microwave antennas derived from the Cassegrain
        telescope. IRE Transactions on Antennas and Propagation 9:140-153,
        section V and Fig. 9.
        https://doi.org/10.1109/TAP.1961.1144976
    """

    def __init__(
        self,
        peak_gain: float = 1,
        min_off_axis: float = 1e-9,
    ):
        super().__init__()
        self.min_off_axis = min_off_axis
        self.peak_gain = peak_gain

    def to_json(self, path: Path):
        data = {"peak_gain": self.peak_gain, "min_off_axis": self.min_off_axis}
        with open(path, "w") as fh:
            json.dump(data, fh)

    @classmethod
    def from_json(cls: Type[T], path: Path) -> T:
        with open(path, "r") as fh:
            data = json.load(fh)
        return cls(
            peak_gain=data["peak_gain"],
            min_off_axis=data["min_off_axis"],
        )

    def copy(self):
        """Return a copy of the current instance."""
        beam = Cassegrain(
            peak_gain=self.peak_gain,
            min_off_axis=self.min_off_axis,
        )
        return beam

    def gain(self, k: NDArray_3xN | NDArray_3, parameters: CassegrainParams) -> NDArray_N | float:
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        if k_len == 0:
            return np.empty((0,), dtype=k.dtype)
        scalar_output = size is None and k_len is None

        p = parameters.pointing
        theta = linalg.vector_angle(p, k, degrees=False)

        lam = scipy.constants.c / parameters.frequency
        a0 = 2 * parameters.outer_radius
        a1 = 2 * parameters.inner_radius

        theta_arr = np.atleast_1d(theta)

        # pointings not close to zero off-axis angle
        inds = np.pi * np.sin(theta_arr) > self.min_off_axis

        if size is not None:
            # If the size is not None we know these are all numpy arrays
            a0, a1, lam = a0[inds], a1[inds], lam[inds]  # type: ignore

        g = np.empty(theta_arr.shape, dtype=np.float64)

        A, B = calculate_cassegrain_AB(theta_arr[inds], lam, a0, a1)
        g[np.logical_not(inds)] = self.peak_gain
        # J1(x) tends to x/2, so A * B tends to 1/4 at boresight.
        g[inds] = 4 * self.peak_gain * A * B

        if scalar_output:
            g = g[0]
        return g
