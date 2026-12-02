#!/usr/bin/env python

from dataclasses import dataclass
from typing import Callable, ClassVar
from numpy.typing import NDArray

import scipy.constants
import numpy as np

from ..beam import Beam, get_and_validate_k_shape
from ..types import (
    NDArray_2,
    NDArray_3,
    NDArray_N,
    NDArray_M,
    NDArray_Mx2,
    NDArray_2xN,
    NDArray_3xN,
    NDArray_MxN,
    NDArray_MxM,
    NDArray_3xNxM,
    NDArray_Mx2xN,
    Parameters,
)

AntennaGain = Callable[[NDArray_3 | NDArray_3xN, NDArray_2 | NDArray_2xN], NDArray_2xN]


def default_element(
    k: NDArray_3 | NDArray_3xN, polarization: NDArray_2 | NDArray_2xN
) -> NDArray_2xN:
    """Element voltage pattern proportional to the cosine of the zenith angle."""
    return np.stack((k[2], k[2]))


@dataclass
class ArrayParams(Parameters):
    """
    Parameters
    ----------
    pointing
        Pointing direction of the phased array
    frequency
        Frequency of the radar
    polarization
        polarization of the incoming wave as Jones vector (complex valued)
    """

    pointing: NDArray_3xN | NDArray_3
    frequency: NDArray_N | float
    polarization: NDArray_2xN | NDArray_2

    pointing_shape: ClassVar[tuple[int, ...]] = (3,)
    frequency_shape: ClassVar[None] = None
    polarization_shape: ClassVar[tuple[int, ...]] = (2,)


class Array(Beam[ArrayParams]):
    """Gain pattern of an antenna array radar receiving/transmitting plane
    waves, i.e in the far field approximation regime. Assumes the same
    antenna is used throughout the array.

    Antennas can be combined into a single channel or multiple depending on
    the shape of the input `antenna` ndarray.

    Parameters
    ----------
    antennas
        `(3, n)` or `(3, n, m)` numpy array of antenna spatial positions,
        where `n` is the number of antennas and `m` is the number of sub-arrays.
        A list of `(3, n)` arrays allows each sub-array to have a different size.
    scaling
        Scaling parameter for the output gain, can be interpreted as an
        antenna element scalar gain.
    polarization
        The Jones vector of the assumed polarization used when calculating
        the gain. Default is Left-hand circular polarized.

    Attributes
    ----------
    channels
        Number of sub-arrays the antenna array has, i.e the number of channels.

    Notes
    -----
    Power gain
        This model defines power gain, not E-field gain

    """

    def __init__(
        self,
        antennas: NDArray_3xN | NDArray_3xNxM | list[NDArray_3xN],
        mutual_coupling_matrix: NDArray_MxM | None = None,
        antenna_element: AntennaGain = default_element,
        polarization: NDArray_2 = np.array([1, 1j]) / np.sqrt(2),
        scaling_factor: float = 1.0,
    ):
        super().__init__()
        if isinstance(antennas, list):
            for arr in antennas:
                assert arr.shape[0] == 3
                assert len(arr.shape) == 2
        else:
            assert antennas.ndim in (2, 3)
            assert antennas.shape[0] == 3
            if antennas.ndim == 2:
                antennas = antennas[:, :, None]

        if not np.all(np.iscomplex(polarization)):
            polarization = polarization.astype(np.complex128)

        self.mutual_coupling_matrix = mutual_coupling_matrix
        self.antennas = antennas
        self.polarization = polarization
        self.antenna_element = antenna_element
        self.scaling_factor = scaling_factor

    def copy(self):
        """Return a copy of the current instance."""
        mem = self.mutual_coupling_matrix
        if mem is not None:
            mem = mem.copy()
        if isinstance(self.antennas, list):
            antennas = [x.copy() for x in self.antennas]
        else:
            antennas = self.antennas.copy()
        return Array(
            antennas=antennas,
            polarization=self.polarization.copy(),
            mutual_coupling_matrix=mem,
            antenna_element=self.antenna_element,
            scaling_factor=self.scaling_factor,
        )

    @property
    def antenna_number(self) -> int:
        """Total number of antennas in the array."""
        if isinstance(self.antennas, list):
            return sum(x.shape[1] for x in self.antennas)
        else:
            return self.antennas.shape[1] * self.antennas.shape[2]

    @property
    def channels(self) -> int:
        """Number of channels returned by complex output."""
        if isinstance(self.antennas, list):
            return len(self.antennas)
        else:
            return self.antennas.shape[2]

    def gain(
        self, k: NDArray_3xN | NDArray_3, parameters: ArrayParams
    ) -> NDArray_N | float:
        """Gain of the antenna array."""
        g = self.channel_signals(k, parameters)

        # coherent intergeneration over channels
        g = np.sum(g, axis=0)
        # NOTE: dividing by antenna number here since the array factor
        #   in power gain is defined as a weighted sum over the inputs
        return np.abs(g) ** 2 * self.scaling_factor / self.antenna_number

    def channel_signals(
        self, k: NDArray_3xN | NDArray_3, parameters: ArrayParams
    ) -> NDArray_MxN | NDArray_M:
        """Complex voltage output signals after summation of antennas and polarization.

        Returns
        -------
            `(c,num_k)` ndarray where `c` is the number of channels
            requested and `num_k` is the number of input wave vectors.
            A single direction and scalar parameters give `(c,)`.
        """
        psi = self.signals(k, parameters, channels=None)
        j_e = np.conj(self.polarization)

        # coherent intergeneration over polarization
        psi_out = psi[:, 0, ...] * j_e[0] + psi[:, 1, ...] * j_e[1]
        return psi_out

    def signals(
        self,
        k: NDArray_3 | NDArray_3xN,
        parameters: ArrayParams,
        channels: list[int] | None = None,
    ) -> NDArray_Mx2xN | NDArray_Mx2:
        """Complex voltage output signals after summation of antennas.

        Returns
        -------
            `(c,2,n)` ndarray where `c` is the number of channels
            requested, `2` are the two polarization axis of the Jones vector
            and `n` is the number of input wave vectors (i.e. a `(3,n)` matrix).
            A single direction and scalar parameters give `(c,2)`.
            If directions or parameters are vectorized, the result is `(c,2,n)`.
        """
        size = parameters.size()
        k_len = get_and_validate_k_shape(size, k)
        scalar_output = size is None and k_len is None
        count = k_len if k_len is not None else size

        inds: NDArray[np.int64] = np.arange(self.channels, dtype=np.int64)
        if channels is not None:
            inds = inds[channels]
        if count == 0:
            return np.empty((len(inds), 2, 0), dtype=np.complex128)
        coupling = self.mutual_coupling_matrix
        source_inds = np.arange(self.channels) if coupling is not None else inds

        p = parameters.pointing
        pol = parameters.polarization
        if k_len is None:
            k = k.reshape((3, 1))
        k = k / np.linalg.norm(k, axis=0)
        if size is None:
            p = p.reshape((3, 1))
            pol = pol.reshape((2, 1))

        count = 1 if count is None else count
        k = np.broadcast_to(k, (3, count))
        pol = np.broadcast_to(pol, (2, count))
        psi = np.empty((len(source_inds), 2, count), dtype=np.complex128)
        wavelength = scipy.constants.c / parameters.frequency
        kp = (k - p) / wavelength

        # r in meters, divide by lambda
        for i, channel in enumerate(source_inds):
            if isinstance(self.antennas, list):
                grp = self.antennas[channel]
            else:
                grp = self.antennas[:, :, channel]

            spat_wave = np.exp(
                1j * np.pi * 2.0 * np.sum(grp[:, :, None] * kp[:, None, :], axis=0)
            )

            psi[i, :, :] = spat_wave.sum(axis=0) * pol

        # This is an approximation assuming that the summed response of the subgroup
        # can be representative of the mutual coupling
        # TODO: There are better Mutual coupling models, they should be implemented specifically
        # for the radar where they work when we need them, this is left here as a reminder of this
        if coupling is not None:
            psi = np.einsum("ij,jpn->ipn", coupling[inds], psi)

        ant_response = self.antenna_element(k, pol)

        psi[:, 0, ...] *= ant_response[None, 0, ...]
        psi[:, 1, ...] *= ant_response[None, 1, ...]

        psi_out = psi.reshape(psi.shape[:-1]) if scalar_output else psi
        return psi_out
