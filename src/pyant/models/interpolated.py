from dataclasses import dataclass
from os import PathLike
from typing import BinaryIO, Literal

import numpy as np
import scipy.interpolate

from ..beam import Beam
from ..types import NDArray_3, NDArray_3xN, NDArray_N, P, Parameters
from ..utils import compute_k_grid

InterpMethods = Literal["bivariate_spline", "linear"]


@dataclass
class InterpolatedParams(Parameters):
    """placeholder"""


class Interpolated(Beam[InterpolatedParams]):
    """Interpolate a beam's linear power gain at fixed model parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.interpolated: (
            scipy.interpolate.LinearNDInterpolator | scipy.interpolate.RectBivariateSpline | None
        ) = None
        self.interpolation_method: InterpMethods | None = None

    def generate_interpolation(
        self,
        beam: Beam[P],
        parameters: P,
        interpolation_method: InterpMethods = "linear",
        centered: bool = True,
        min_elevation: float = 0.0,
        resolution: int = 1000,
    ) -> None:
        if not isinstance(beam, Beam):
            raise TypeError(f"Can only interpolate Beam, not '{type(beam)}'")

        if parameters.size() is not None:
            raise ValueError("Can only interpolate a beam with scalar parameters")

        if "pointing" not in parameters.keys:
            pointing = np.array([0, 0, 1], dtype=np.float64)
        else:
            pointing = parameters.pointing  # type: ignore

        cmin = np.cos(np.radians(min_elevation))
        S, _, k, inds, kx, ky = compute_k_grid(pointing, resolution, centered, cmin)
        S = np.zeros_like(S)
        S[inds] = beam.gain(k[:, inds], parameters)

        if interpolation_method == "linear":
            self.interpolated = scipy.interpolate.LinearNDInterpolator(k[:2, :].T, S)
        elif interpolation_method == "bivariate_spline":
            S = S.reshape(resolution, resolution)
            self.interpolated = scipy.interpolate.RectBivariateSpline(kx, ky, S)

        else:
            raise ValueError(
                f"Interpolation method '{interpolation_method}' not supported,"
                f"{InterpMethods} are avalible",
            )
        self.interpolation_method = interpolation_method

    def save(self, fname: str | PathLike[str] | BinaryIO) -> None:
        np.save(fname, np.asarray(self.interpolated, dtype=object))

    def load(self, fname: str | PathLike[str] | BinaryIO) -> None:
        self.interpolated = np.load(fname, allow_pickle=True).item()
        if isinstance(self.interpolated, scipy.interpolate.RectBivariateSpline):
            self.interpolation_method = "bivariate_spline"
        else:
            self.interpolation_method = "linear"

    def gain(self, k: NDArray_3xN | NDArray_3, parameters: InterpolatedParams) -> NDArray_N | float:
        if self.interpolated is None:
            raise ValueError("Generate or load an interpolation before evaluating gain")
        if isinstance(self.interpolated, scipy.interpolate.RectBivariateSpline):
            return self.interpolated(k[0, ...], k[1, ...], grid=False)
        return self.interpolated(k[0, ...], k[1, ...])
