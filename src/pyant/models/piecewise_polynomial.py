from collections.abc import Sequence

import numpy as np
from numpy.polynomial.polynomial import polyval, polyvander
from numpy.typing import ArrayLike

from ..beam import Beam, get_and_validate_k_shape
from ..types import NDArray_3, NDArray_3xN, NDArray_N
from .polynomial import PolynomialParams


def _validate_breakpoints(breakpoints: ArrayLike) -> NDArray_N:
    angles = np.array(breakpoints, dtype=np.float64)
    if (
        angles.ndim != 1
        or angles.size < 2
        or not np.all(np.isfinite(angles))
        or angles[0] < 0
        or angles[-1] > np.pi
        or np.any(np.diff(angles) <= 0)
    ):
        raise ValueError("breakpoints must be strictly increasing angles in [0, pi] radians")
    return angles


def _segment_coordinates(theta: NDArray_N, breakpoints: NDArray_N) -> tuple[NDArray_N, NDArray_N]:
    segment = np.asarray(np.searchsorted(breakpoints[1:-1], theta, side="right"))
    left = breakpoints[segment]
    fraction = np.asarray((theta - left) / (breakpoints[segment + 1] - left))
    return segment, fraction


class PiecewisePolynomial(Beam[PolynomialParams]):
    """Axisymmetric power gain from continuous piecewise polynomials in dB.

    Give the off-axis angles delimiting the segments in radians and one
    coefficient vector per segment, in ascending powers of the fractional
    distance from its left endpoint. Adjacent segments must agree in value
    at the join. Gain outside the fitted angular range is NaN.

    The angle-based representation follows the PROOF-3 example shown in
    section 4.1 and Fig. 6(a) of [^1].

    [^1]: Boettcher L & Kebschull C (2021) Enhancement of the PROOF software for
        space debris observation modelling and simulation. 8th European Conference
        on Space Debris.
        https://conference.sdo.esoc.esa.int/proceedings/sdc8/paper/155
    """

    def __init__(self, breakpoints: ArrayLike, coefficients: Sequence[ArrayLike]):
        self.breakpoints = _validate_breakpoints(breakpoints)
        if len(coefficients) != self.breakpoints.size - 1:
            raise ValueError("Supply one coefficient array per segment")
        self.coefficients = tuple(np.array(coef, dtype=np.float64) for coef in coefficients)
        for coef in self.coefficients:
            if coef.ndim != 1 or coef.size == 0 or not np.all(np.isfinite(coef)):
                raise ValueError(
                    "Each coefficient array must be finite, nonempty and one-dimensional"
                )
        for i in range(1, len(self.coefficients)):
            left = polyval(1.0, self.coefficients[i - 1])
            right = self.coefficients[i][0]
            if not np.isclose(left, right, rtol=0, atol=1e-8):
                raise ValueError(f"Gain must be continuous at breakpoint {i}")

    @classmethod
    def fit(
        cls,
        off_axis_angles: ArrayLike,
        gains_db: ArrayLike,
        breakpoints: ArrayLike,
        degree: int | Sequence[int],
    ) -> "PiecewisePolynomial":
        """Fit sampled gain in dB with a shared gain value at every segment join.

        Specify one degree for all segments or a degree per segment.
        The angles and breakpoints are in radians.
        """
        breaks = _validate_breakpoints(breakpoints)
        angles = np.asarray(off_axis_angles, dtype=np.float64)
        gains = np.asarray(gains_db, dtype=np.float64)
        if angles.ndim != 1 or angles.shape != gains.shape or not np.all(np.isfinite(gains)):
            raise ValueError("Supply one finite gain value in dB per off-axis angle")
        if np.any(~np.isfinite(angles)) or np.any((angles < breaks[0]) | (angles > breaks[-1])):
            raise ValueError("Sample angles must lie within the breakpoints")

        degrees = np.asarray(degree)
        if degrees.ndim == 0:
            degrees = np.full(breaks.size - 1, degrees.item())
        if (
            degrees.shape != (breaks.size - 1,)
            or not np.issubdtype(degrees.dtype, np.integer)
            or np.any(degrees < 0)
        ):
            raise ValueError("Supply a nonnegative integer degree for each segment")

        segment, fraction = _segment_coordinates(angles, breaks)
        # A constant segment shares one coefficient between both endpoints.
        endpoint = np.concatenate(([0], np.cumsum(degrees > 0)))
        first_interior = int(endpoint[-1]) + 1
        interior_counts = np.maximum(degrees - 1, 0)
        design = np.zeros((angles.size, first_interior + int(interior_counts.sum())))
        rows = np.arange(angles.size)
        design[rows, endpoint[segment]] = 1 - fraction
        design[rows, endpoint[segment + 1]] += fraction

        # The extra basis functions t*(1-t)*t**j vanish at both endpoints.
        start = first_interior
        for i, count in enumerate(interior_counts):
            if count > 0:
                mask = segment == i
                t = fraction[mask]
                design[mask, start : start + count] = (t * (1 - t))[:, None] * polyvander(
                    t, count - 1
                )
                start += count

        solution, _, rank, _ = np.linalg.lstsq(design, gains, rcond=None)
        if rank < design.shape[1]:
            raise ValueError(
                "Too few independent sample angles for the requested segments and degrees"
            )

        coefficients = []
        start = first_interior
        for i, order in enumerate(degrees):
            coef = np.zeros(order + 1)
            coef[0] = solution[endpoint[i]]
            if order > 0:
                coef[1] = solution[endpoint[i + 1]] - coef[0]
            if order > 1:
                correction = solution[start : start + order - 1]
                coef[1:-1] += correction
                coef[2:] -= correction
                start += order - 1
            coefficients.append(coef)
        return cls(breaks, coefficients)

    def off_axis_gain(self, theta: NDArray_N | float) -> NDArray_N | float:
        """Return linear power gain at off-axis angles in radians."""
        angles = np.asarray(theta, dtype=np.float64)
        lower, upper = self.breakpoints[[0, -1]]
        # Allow roundoff when a Cartesian direction lands on a fitted endpoint.
        tolerance = 8 * np.finfo(float).eps
        valid = (angles >= lower - tolerance) & (angles <= upper + tolerance)
        segment, fraction = _segment_coordinates(np.clip(angles, lower, upper), self.breakpoints)
        gain = np.full(angles.shape, np.nan)
        for i, coef in enumerate(self.coefficients):
            mask = valid & (segment == i)
            gain[mask] = 10 ** (polyval(fraction[mask], coef) / 10)
        return gain[()] if angles.ndim == 0 else gain

    def gain(self, k: NDArray_3 | NDArray_3xN, parameters: PolynomialParams) -> NDArray_N | float:
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        pointing = parameters.pointing
        if size is None and k_len is not None:
            pointing = pointing[:, None]
        elif size is not None and k_len is None:
            k = k[:, None]
        dot = np.sum(k * pointing, axis=0)
        cross = np.linalg.norm(np.linalg.cross(k, pointing, axis=0), axis=0)
        angle = np.where((cross == 0) & (dot == 0), np.nan, np.arctan2(cross, dot))
        return self.off_axis_gain(angle)
