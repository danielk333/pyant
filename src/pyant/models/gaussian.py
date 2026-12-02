from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.constants

from ..beam import Beam, get_and_validate_k_shape
from ..types import NDArray_3, NDArray_3xN, NDArray_N, Parameters


@dataclass
class GaussianParams(Parameters):
    """
    Parameters
    ----------
    pointing
        Pointing direction of the array by phasing
    normal_pointing
        Pointing direction of the planar array
    frequency
        Frequency of the radar
    radius
        Radius of array
    beam_width_scaling
        Multiplier for the broadside half-power angle.
    """

    pointing: NDArray_3xN | NDArray_3
    normal_pointing: NDArray_3xN | NDArray_3
    frequency: NDArray_N | float
    radius: NDArray_N | float
    beam_width_scaling: NDArray_N | float

    pointing_shape: ClassVar[tuple[int, ...]] = (3,)
    normal_pointing_shape: ClassVar[tuple[int, ...]] = (3,)
    frequency_shape: ClassVar[None] = None
    radius_shape: ClassVar[None] = None
    beam_width_scaling_shape: ClassVar[None] = None


class Gaussian(Beam[GaussianParams]):
    """Power pattern of a planar array with a circular Gaussian taper.

    The Fourier transform is evaluated at the direction offset projected
    onto the aperture plane [^1]. The peak gain scales with projected
    aperture area, a narrow-beam approximation.

    Parameters
    ----------
    peak_gain
        Peak linear power gain with the beam pointed along the array normal.
    min_off_axis
        Compatibility argument for callers of the previous basis calculation.
        The aperture projection is continuous at broadside.

    [^1]: Balanis CA (2016) Antenna Theory: Analysis and Design, 4th ed.,
        sections 6.10 and 12.9. Wiley.
    """

    def __init__(
        self,
        peak_gain: float = 1,
        min_off_axis: float = 1e-9,
    ):
        super().__init__()
        self.min_off_axis = min_off_axis
        self.peak_gain = peak_gain

    def copy(self):
        """Return a copy of the current instance."""
        return Gaussian(
            peak_gain=self.peak_gain,
            min_off_axis=self.min_off_axis,
        )

    def gain(self, k: NDArray_3xN | NDArray_3, parameters: GaussianParams) -> NDArray_N | float:
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        if k_len == 0:
            return np.empty((0,), dtype=k.dtype)
        pointing = parameters.pointing
        normal = parameters.normal_pointing
        lam = scipy.constants.c / parameters.frequency
        radius = parameters.radius
        alph = parameters.beam_width_scaling

        pointing = pointing / np.linalg.norm(pointing, axis=0)
        normal = normal / np.linalg.norm(normal, axis=0)
        scan_cosine = np.sum(pointing * normal, axis=0)

        k0 = k / np.linalg.norm(k, axis=0)
        if size is not None and k_len is None:
            k0 = k0[:, None]
        elif k_len is not None and size is None:
            pointing = pointing[:, None]
            normal = normal[:, None]

        offset = k0 - pointing
        aperture_offset = offset - np.sum(offset * normal, axis=0) * normal
        # A broadside look at the half-power angle has projected offset sin(half_angle).
        half_angle = alph * lam / (4 * radius)
        exponent = np.log(2) * np.sum(aperture_offset**2, axis=0) / np.sin(half_angle)**2
        return self.peak_gain * np.where(scan_cosine >= 0, scan_cosine, np.nan) * np.exp(-exponent)
