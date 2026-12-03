import numpy as np
import spacecoords.spherical as sph
from numpy.typing import NDArray
from spacecoords import linalg

from .beam import get_and_validate_k_shape
from .types import (
    NDArray_2xN,
    NDArray_3,
    NDArray_3xN,
    NDArray_MxM,
    NDArray_N,
    ParamError,
    Parameters,
)


def local_to_pointing(
    k: NDArray_3xN | NDArray_3,
    parameters: Parameters,
) -> tuple[NDArray_N | float, NDArray_N | float]:
    """Convert from local wave vector direction to bore-sight relative
    longitudinal and transverse angles.
    """
    if "pointing" not in parameters.keys:
        raise ParamError("Can only transform to boresight coordinates with pointing")

    size = parameters.size()
    k_len = get_and_validate_k_shape(size, k)
    if k_len == 0:
        return np.empty((0,), dtype=k.dtype), np.empty((0,), dtype=k.dtype)

    azelr = sph.cart_to_sph(np.asarray(parameters.pointing, dtype=float))  # type: ignore

    k = k / np.linalg.norm(k, axis=0)

    Rz = linalg.rot_mat_z(azelr[0, ...], degrees=False)
    Rx = linalg.rot_mat_x(np.pi / 2 - azelr[1, ...], degrees=False)

    # Look direction rotated into the radar's boresight system
    kb = np.einsum("ij...,j...->i...", Rx, np.einsum("ij...,j...->i...", Rz, k))

    # angle of kb from y;z plane, clock wise
    # ( https://www.cv.nrao.edu/~sransom/web/Ch3.html )
    phi = np.arcsin(np.clip(kb[0, ...], -1, 1))  # Angle to the left or right of boresight

    # angle of kb from x;z plane, counter-clock wise
    # ( https://www.cv.nrao.edu/~sransom/web/Ch3.html )
    theta = np.arcsin(np.clip(kb[1, ...], -1, 1))  # Angle above or below boresight

    return theta, phi


def pointing_to_local(
    theta: NDArray_N | float,
    phi: NDArray_N | float,
    parameters: Parameters,
) -> NDArray_3xN | NDArray_3:
    """Convert from bore-sight relative longitudinal and transverse angles
    to a local unit direction in front of the aperture.
    """
    if "pointing" not in parameters.keys:
        raise ParamError("Can only transform to boresight coordinates with pointing")

    azelr = sph.cart_to_sph(np.asarray(parameters.pointing, dtype=float))  # type: ignore
    x, y = np.broadcast_arrays(np.sin(phi), np.sin(theta))
    z_squared = 1 - x**2 - y**2
    if np.any(z_squared < -4 * np.finfo(float).eps):
        raise ValueError("theta and phi do not describe a unit direction")
    kb = np.stack((x, y, np.sqrt(np.maximum(z_squared, 0))))
    get_and_validate_k_shape(parameters.size(), kb)

    Rz = linalg.rot_mat_z(azelr[0, ...], degrees=False)
    Rx = linalg.rot_mat_x(np.pi / 2 - azelr[1, ...], degrees=False)

    # Look direction rotated from the radar's boresight system
    return np.einsum("ji...,j...->i...", Rz, np.einsum("ji...,j...->i...", Rx, kb))


def _clint(p: float, c: float, lim: float = 1) -> tuple[float, float]:
    """clip interval [p-c, p+c] to [-lim, lim] (lim=1 by default)"""
    x = np.clip([p - c, p + c], -lim, lim)
    return x[0], x[1]


def compute_j_grid(resolution: int) -> tuple[NDArray_2xN, NDArray_MxM, NDArray_MxM]:
    """Compute a grid of polarizations with given resolution"""
    size = resolution**2
    thx = np.linspace(0, 2 * np.pi, num=resolution)
    thy = np.linspace(0, 2 * np.pi, num=resolution)

    jones_vecs = np.zeros((2, size), dtype=np.complex128)

    thxmat, thymat = np.meshgrid(thx, thy, sparse=False, indexing="ij")

    jones_vecs[0, :] = np.exp(1j * thxmat.ravel()) / np.sqrt(2)
    jones_vecs[1, :] = np.exp(1j * thymat.ravel()) / np.sqrt(2)

    return jones_vecs, thxmat, thymat


def compute_k_grid(
    pointing: NDArray_3, resolution: int, centered: bool, cmin: float
) -> tuple[NDArray_N, NDArray[np.float64], NDArray_3xN, NDArray[np.bool_], NDArray_N, NDArray_N]:
    """Compute a grid of wave vector directions with given resolution"""
    if centered:
        kx = np.linspace(*_clint(pointing[0], cmin), num=resolution)
        ky = np.linspace(*_clint(pointing[1], cmin), num=resolution)
    else:
        kx = np.linspace(-cmin, cmin, num=resolution)
        ky = np.linspace(-cmin, cmin, num=resolution)

    K = np.zeros((resolution, resolution, 2))

    # TODO: Refactor evaluation of function on a hemispherical domain to a function"
    K[:, :, 0], K[:, :, 1] = np.meshgrid(kx, ky, sparse=False, indexing="ij")
    size = resolution**2
    k = np.empty((3, size), dtype=np.float64)
    k[0, :] = K[:, :, 0].reshape(1, size)
    k[1, :] = K[:, :, 1].reshape(1, size)

    # circles in k space, centered on vertical and pointing, respectively
    z2 = k[0, :] ** 2 + k[1, :] ** 2
    z2_c = (pointing[0] - k[0, :]) ** 2 + (pointing[1] - k[1, :]) ** 2

    if centered:
        inds = np.logical_and(z2_c < cmin**2, z2 <= 1.0)
    else:
        inds = z2 < cmin**2
    not_inds = np.logical_not(inds)

    k[2, inds] = np.sqrt(1.0 - z2[inds])
    k[2, not_inds] = 0
    S = np.ones((size,)) * np.nan

    return S, K, k, inds, kx, ky
