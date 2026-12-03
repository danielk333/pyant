from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.polynomial import polyval
from numpy.typing import ArrayLike

from ..beam import Beam, get_and_validate_k_shape
from ..types import NDArray_3, NDArray_3xN, NDArray_N, Parameters


@dataclass
class PolynomialParams(Parameters):
    """Axis of the polynomial pattern in local Cartesian coordinates."""

    pointing: NDArray_3 | NDArray_3xN
    pointing_shape: ClassVar[tuple[int, ...]] = (3,)


class Polynomial(Beam[PolynomialParams]):
    """Axisymmetric power pattern from a polynomial in the off-axis cosine.

    Coefficients describe the field amplitude in ascending order of power.
    Gain is the squared magnitude of the field on the full sphere.
    """

    def __init__(self, coefficients: ArrayLike):
        self.coefficients = np.array(coefficients, dtype=np.complex128)
        if self.coefficients.ndim != 1 or self.coefficients.size == 0:
            raise ValueError("coefficients must be a nonempty one-dimensional array")

    def gain(self, k: NDArray_3 | NDArray_3xN, parameters: PolynomialParams) -> NDArray_N | float:
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        pointing = parameters.pointing
        if size is None and k_len is not None:
            pointing = pointing[:, None]
        elif size is not None and k_len is None:
            k = k[:, None]
        cosine = np.sum(k * pointing, axis=0) / (
            np.linalg.norm(k, axis=0) * np.linalg.norm(pointing, axis=0)
        )
        return np.abs(polyval(cosine, self.coefficients)) ** 2

    def normalize(self, parameters: PolynomialParams) -> NDArray_N | float:
        """Return the factor that gives unit mean gain over the full sphere."""
        # An n-point Gauss-Legendre rule integrates the power polynomial of degree 2n-2.
        cosine, weights = leggauss(self.coefficients.size)
        mean = np.dot(weights, np.abs(polyval(cosine, self.coefficients)) ** 2) / 2
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError("Normalization requires positive finite mean gain")
        scale = 1 / mean
        size = parameters.size()
        return scale if size is None else np.full(size, scale)
