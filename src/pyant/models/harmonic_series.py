from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from scipy import special

from ..beam import Beam, get_and_validate_k_shape
from ..types import NDArray_3, NDArray_3xN, NDArray_N, Parameters


@dataclass
class HarmonicSeriesParams(Parameters):
    """Local Cartesian direction of the expansion's zenith."""

    pointing: NDArray_3 | NDArray_3xN = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    pointing_shape: ClassVar[tuple[int, ...]] = (3,)


class HarmonicSeries(Beam[HarmonicSeriesParams]):
    """Power pattern from an expansion of the field in spherical harmonics.

    Supply a mapping from (degree, order) to coefficients of the orthonormal
    complex harmonics. Gain is the squared magnitude of the summed field.
    The expansion frame is rotated by the shortest rotation from local +z
    to the pointing direction. Pointing at local -z uses a half turn about +x.
    Within the expansion frame, azimuth is measured from +x toward +y.

    The harmonic convention and orthogonality are given in NIST DLMF
    equations 14.30.1 and 14.30.8, https://dlmf.nist.gov/14.30.
    """

    def __init__(self, coefficients: Mapping[tuple[int, int], complex]):
        if any(abs(order) > degree for degree, order in coefficients):
            raise ValueError("Harmonic orders must satisfy abs(order) <= degree")
        self.coefficients = dict(coefficients)

    def gain(
        self, k: NDArray_3 | NDArray_3xN, parameters: HarmonicSeriesParams
    ) -> NDArray_N | float:
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        pointing = parameters.pointing
        length = np.linalg.norm(pointing, axis=0)
        if np.any(length == 0):
            raise ValueError("pointing must be a nonzero direction")
        pointing = pointing / length
        if size is None and k_len is not None:
            pointing = pointing[:, None]
        elif size is not None and k_len is None:
            k = k[:, None]

        # The rotation axis is local zenith crossed with pointing. At the
        # poles +x gives a deterministic axis for the zero or half turn.
        px, py, cosine = pointing
        sine = np.hypot(px, py)
        axis = np.stack(
            (
                np.divide(-py, sine, out=np.ones_like(sine), where=sine > 0),
                np.divide(px, sine, out=np.zeros_like(sine), where=sine > 0),
                np.zeros_like(sine),
            )
        )
        # Apply the inverse rotation to express the look in the expansion frame.
        x, y, z = (
            cosine * k
            - sine * np.linalg.cross(axis, k, axis=0)
            + (1 - cosine) * np.sum(axis * k, axis=0) * axis
        )
        polar = np.arctan2(np.hypot(x, y), z)
        azimuth = np.arctan2(y, x)
        field = np.zeros_like(polar, dtype=np.complex128)
        for (degree, order), coefficient in self.coefficients.items():
            if hasattr(special, "sph_harm_y"):
                harmonic = special.sph_harm_y(degree, order, polar, azimuth)
            else:
                # SciPy before 1.15 uses the opposite angular order. Current releases removed it.
                harmonic = getattr(special, "sph_harm")(order, degree, azimuth, polar)  # noqa: B009
            field += coefficient * harmonic
        return np.abs(field) ** 2

    def normalize(self, parameters: HarmonicSeriesParams) -> NDArray_N | float:
        """Return the factor that gives unit mean gain over the full sphere."""
        power = sum(abs(coefficient) ** 2 for coefficient in self.coefficients.values())
        if not np.isfinite(power) or power <= 0:
            raise ValueError("Normalization requires positive finite mean gain")
        scale = 4 * np.pi / power
        size = parameters.size()
        return scale if size is None else np.full(size, scale)
