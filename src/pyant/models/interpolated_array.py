from dataclasses import dataclass
from os import PathLike
from typing import Any, BinaryIO, ClassVar, cast

import numpy as np
import scipy.interpolate

from ..beam import Beam, get_and_validate_k_shape
from ..types import (
    NDArray_3,
    NDArray_3xN,
    NDArray_M,
    NDArray_MxN,
    NDArray_N,
    Parameters,
)
from . import array


def plane_wave_compund(kp: NDArray_3xN, r: NDArray_MxN) -> NDArray_MxN:
    """The complex plane wave function.

    Parameters
    ----------
    kp : numpy.ndarray
        Wave-vectors minus pointing direction (wave propagation directions)
    r : numpy.ndarray
        Spatial locations normalized by wavelength (Antenna positions in space)
    """
    # in this, rows are antennas and columns are wave directions
    wave = np.exp(1j * np.pi * 2.0 * np.dot(r, kp))
    return wave


@dataclass
class InterpolatedArrayParams(Parameters):
    """
    Parameters
    ----------
    pointing
        Pointing direction of the array
    """

    pointing: NDArray_3xN | NDArray_3

    pointing_shape: ClassVar[tuple[int, ...]] = (3,)


class InterpolatedArray(Beam[InterpolatedArrayParams]):
    """Interpolated array power gain and complex voltages for selected channels.

    The array factor depends on the wave and pointing directions through
    $\\mathbf{q} = \\mathbf{k} - \\mathbf{p}$, turning the 4D problem
    into a 3D problem. Each table uses a fixed frequency, polarization and
    antenna element pattern. Use an array without mutual coupling. A 2D table
    uses a fixed pointing direction. Evaluate the element pattern on the
    upper hemisphere.

    Each cached channel interpolates the response relative to the mean
    position of its antennas. The phase from that position is evaluated
    analytically at lookup.

    """

    def __init__(self) -> None:
        super().__init__()
        self.channels: int | None = None
        self.interp_dims: int | None = None
        self.interpolated: scipy.interpolate.RegularGridInterpolator | None = None
        self.interpolated_antenna: scipy.interpolate.RegularGridInterpolator | None = None
        self.interpolated_channels: (
            list[scipy.interpolate.RegularGridInterpolator | None] | None
        ) = None
        self.channel_centers: NDArray_MxN | None = None
        self._gain_scale = 1.0

    def save(self, fname: str | PathLike[str] | BinaryIO) -> None:
        if self.channels is None or self.interpolated_channels is None:
            raise ValueError("Generate or load an interpolation before saving it")
        datas = {
            f"interp_chan{ind}": np.asarray(interpolator)
            for ind, interpolator in enumerate(self.interpolated_channels)
            if interpolator is not None
        }
        datas["interpolated"] = np.asarray(self.interpolated)
        datas["interpolated_element_response"] = np.asarray(self.interpolated_antenna)
        datas["channels"] = np.asarray(self.channels, dtype=np.int64)
        datas["channel_centers"] = np.asarray(self.channel_centers)
        datas["interp_dims"] = np.asarray(self.interp_dims)
        datas["gain_scale"] = np.asarray(self._gain_scale)
        # All archive keys are generated here and are distinct from NumPy's options.
        np.savez(fname, **cast(dict[str, Any], datas))

    def load(self, fname: str | PathLike[str] | BinaryIO) -> None:
        with np.load(fname, allow_pickle=True) as data:
            channels = int(data["channels"])
            channel_centers = data["channel_centers"]
            interp_dims = int(data["interp_dims"])
            channel_keys = [f"interp_chan{ind}" for ind in range(channels)]
            channel_interpolators = [
                data[key].item() if key in data else None for key in channel_keys
            ]
            total_interpolator = data["interpolated"].item()
            element_interpolator = data["interpolated_element_response"].item()
            gain_scale = float(data["gain_scale"])

        self.channels = channels
        self.channel_centers = channel_centers
        self.interp_dims = interp_dims
        self.interpolated_channels = channel_interpolators
        self.interpolated = total_interpolator
        self.interpolated_antenna = element_interpolator
        self._gain_scale = gain_scale

    def generate_interpolation(
        self,
        beam: array.Array,
        parameters: array.ArrayParams,
        min_elevation: float = 0.0,
        interpolate_channels: list[int] | None = None,
        resolution: tuple[int, int] | tuple[int, int, int] = (1000, 1000),
    ) -> None:
        """Generate an interpolated version of Array

        Parameters
        ----------
        interpolate_channels
            Indices of channels for which to cache complex voltages.

        """
        if not isinstance(beam, array.Array):
            raise TypeError(f"Can only interpolate Array, not '{type(beam)}'")

        if parameters.size() is not None:
            raise ValueError("Can only interpolate an array with scalar parameters")
        if beam.mutual_coupling_matrix is not None:
            raise ValueError("InterpolatedArray does not support mutual coupling")

        p = parameters.pointing

        gain_scale = beam.scaling_factor / beam.antenna_number
        pol = parameters.polarization

        wavelength = scipy.constants.c / parameters.frequency
        cmin = np.cos(np.radians(min_elevation))

        size_k = np.prod(resolution[:2])
        k = np.empty((3, size_k), dtype=np.float64)
        kx = np.linspace(-cmin, cmin, num=resolution[0])
        ky = np.linspace(-cmin, cmin, num=resolution[1])
        xv, yv = np.meshgrid(kx, ky, sparse=False, indexing="ij")
        k[0, :] = xv.reshape(1, size_k)
        k[1, :] = yv.reshape(1, size_k)
        xy2 = k[0, :] ** 2 + k[1, :] ** 2
        visible = xy2 <= 1.0
        k[2, :] = np.sqrt(np.maximum(1 - xy2, 0))

        grid: tuple[NDArray_N, ...]
        if len(resolution) == 2:
            kp = k[:, :] - p[:, None]
            grid = (kx - p[0], ky - p[1])
            inds = visible
        else:
            size = np.prod(resolution)
            grid = tuple(np.linspace(-2.0, 2.0, num=n) for n in resolution)
            kp = np.array(np.meshgrid(*grid, indexing="ij")).reshape(3, size)
            inds = slice(None)

        size = kp.shape[1]
        sum_psi = np.zeros((size,), dtype=np.complex128)
        channel_interpolators: list[scipy.interpolate.RegularGridInterpolator | None] = [
            None
        ] * beam.channels
        channel_centers = np.zeros((beam.channels, 3))
        pol_grid = np.broadcast_to(pol[:, None], (2, int(np.count_nonzero(visible))))
        element = beam.antenna_element(k[:, visible], pol_grid)
        ant_response = np.zeros(size_k, dtype=np.complex128)
        ant_response[visible] = beam.polarization.conj() @ (element * pol_grid)
        element_interpolator = scipy.interpolate.RegularGridInterpolator(
            (kx, ky),
            ant_response.reshape(*resolution[:2]),
            bounds_error=False,
        )

        sample_q = kp[:, inds]
        for i in range(beam.channels):
            grp = beam.antennas[i] if isinstance(beam.antennas, list) else beam.antennas[:, :, i]
            positions = grp.T / wavelength
            if interpolate_channels is None or i not in interpolate_channels:
                sum_psi[inds] += plane_wave_compund(sample_q, positions).sum(axis=0)
                continue

            # Translating a channel adds a common phase to its antenna responses.
            center = positions.sum(axis=0) / max(1, len(positions))
            channel_centers[i] = center
            response = plane_wave_compund(sample_q, positions - center).sum(axis=0)
            center_phase = 2 * np.pi * np.einsum("i,in->n", center, sample_q)
            sum_psi[inds] += response * np.exp(1j * center_phase)
            channel_response = np.zeros(size, dtype=np.complex128)
            channel_response[inds] = response
            channel_interpolators[i] = scipy.interpolate.RegularGridInterpolator(
                grid,
                channel_response.reshape(resolution),
                bounds_error=False,
            )
        total_interpolator = scipy.interpolate.RegularGridInterpolator(
            grid,
            np.abs(sum_psi).reshape(resolution),
            bounds_error=False,
        )
        self.channels = beam.channels
        self.interp_dims = len(resolution)
        self.channel_centers = channel_centers
        self.interpolated_channels = channel_interpolators
        self.interpolated = total_interpolator
        self.interpolated_antenna = element_interpolator
        self._gain_scale = gain_scale

    def channel_signals(
        self,
        k: NDArray_3xN | NDArray_3,
        parameters: InterpolatedArrayParams,
        channels: list[int] | None = None,
    ) -> NDArray_MxN | NDArray_M:
        """Return the interpolated complex channel voltages after polarization projection.

        Parameters
        ----------
        channels
            Channel indices in the desired output order. By default, return every
            channel in array order. Channels without a cached response return NaN.

        Returns
        -------
        numpy.ndarray
            A complex array with shape `(c,)` for a single direction and scalar
            parameters, or `(c, n)` for vectorized directions or parameters.
        """
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        if (
            self.channels is None
            or self.interpolated_channels is None
            or self.interpolated_antenna is None
            or self.channel_centers is None
        ):
            raise ValueError("Generate or load an interpolation before evaluating channel signals")
        channel_indices = range(self.channels) if channels is None else channels
        if k_len == 0 or size == 0:
            return np.empty((len(channel_indices), 0), dtype=np.complex128)

        p = parameters.pointing

        kn = k / np.linalg.norm(k, axis=0)
        if size is not None and k_len is not None:
            kpn = kn - p
        elif size is not None and k_len is None:
            kpn = kn[:, None] - p
        elif size is None and k_len is not None:
            kpn = kn - p[:, None]
        elif size is None and k_len is None:
            kpn = kn - p
        g_size = kpn.shape[1] if len(kpn.shape) > 1 else 1

        signals = np.full((len(channel_indices), g_size), np.nan, dtype=np.complex128)
        offsets = kpn[: self.interp_dims, ...].T
        for ind, ci in enumerate(channel_indices):
            interpolator = self.interpolated_channels[ci]
            if interpolator is not None:
                center_phase = 2 * np.pi * np.einsum("i,i...->...", self.channel_centers[ci], kpn)
                signals[ind, :] = interpolator(offsets) * np.exp(1j * center_phase)

        ant_response = self.interpolated_antenna(kn[:2, ...].T)
        signals *= ant_response[None, :]
        if len(kpn.shape) == 1:
            return signals[:, 0]
        return signals

    def gain(
        self,
        k: NDArray_3xN | NDArray_3,
        parameters: InterpolatedArrayParams,
    ) -> NDArray_N | float:
        """Gain of the antenna array."""
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        if k_len == 0 or size == 0:
            return np.empty((0,), dtype=np.float64)
        if self.interpolated is None or self.interpolated_antenna is None:
            raise ValueError("Generate or load an interpolation before evaluating gain")
        scalar_output = size is None and k_len is None

        p = parameters.pointing

        kn = k / np.linalg.norm(k, axis=0)
        if size is not None and k_len is not None:
            kpn = kn - p
        elif size is not None and k_len is None:
            kpn = kn[:, None] - p
            kn = np.broadcast_to(kn.reshape((3, 1)), (3, size))
        elif size is None and k_len is not None:
            kpn = kn - p[:, None]
        elif scalar_output:
            kpn = kn - p

        if self.interp_dims == 3:
            g = self.interpolated(kpn[:3, ...].T)
        else:
            g = self.interpolated(kpn[:2, ...].T)

        ant_response = self.interpolated_antenna(kn[:2, ...].T)

        g = (g * np.abs(ant_response)) ** 2 * self._gain_scale
        if scalar_output:
            g = g[0]
        return g
