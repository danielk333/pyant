#!/usr/bin/env python

from dataclasses import dataclass
import numpy as np
from typing import ClassVar
import scipy.constants

from ..beam import Beam
from ..types import NDArray_3, NDArray_3xN, NDArray_N, Parameters
from ..utils import local_to_pointing


@dataclass
class PhasedFiniteCylindricalParabolaParams(Parameters):
    """
    Parameters
    ----------
    pointing
        Pointing direction of the boresight
    frequency
        Frequency of the radar
    width
        Reflector panel width (axial/azimuth dimension) in meters.
    height
        Reflector panel height (perpendicular/elevation dimension) in meters.
    aperture_width
        Length of the feed in meters. Typical value is same as reflector width.
    depth
        Perpendicular distance from feed to reflector in meters
    phase_steering
        Normalized feed phase gradient. Use sin(phi) for a nominal steering
        angle phi. The geometric spillover approximation uses this value as an angle.
    """

    pointing: NDArray_3xN | NDArray_3
    frequency: NDArray_N | float
    height: NDArray_N | float
    width: NDArray_N | float
    aperture_width: NDArray_N | float
    phase_steering: NDArray_N | float
    depth: NDArray_N | float

    pointing_shape: ClassVar[tuple[int, ...]] = (3,)
    frequency_shape: ClassVar[None] = None
    height_shape: ClassVar[None] = None
    width_shape: ClassVar[None] = None
    aperture_width_shape: ClassVar[None] = None
    phase_steering_shape: ClassVar[None] = None
    depth_shape: ClassVar[None] = None


class PhasedFiniteCylindricalParabola(Beam[PhasedFiniteCylindricalParabolaParams]):
    """A finite Cylindrical Parabola with a phased finite receiver line feed
        in the longitudinal direction, i.e. in the direction of the cylinder axis.

    Notes
    ------
    Power gain
        This model defines power gain, not E-field gain
    Peak gain
        Custom (measured or more accurately estimated) peak gain at boresight can
        be input, otherwise assumes width and height >> wavelength and approximates
        integral with analytic form.

    """

    def __init__(
        self,
        peak_gain: float | None = None,
    ):
        super().__init__()
        self.peak_gain = peak_gain

    def copy(self):
        """Return a copy of the current instance."""
        return PhasedFiniteCylindricalParabola(
            peak_gain=self.peak_gain,
        )

    def normalize(
        self,
        parameters: PhasedFiniteCylindricalParabolaParams,
    ) -> NDArray_N | float:
        """Calculate the large-aperture normalization using the illuminated width."""
        wavelength = scipy.constants.c / parameters.frequency
        return 4 * np.pi * self._effective_width(parameters) * parameters.height / wavelength**2

    @staticmethod
    def _effective_width(parameters: PhasedFiniteCylindricalParabolaParams) -> NDArray_N | float:
        # TODO: The phasing term uses sin(phi), while the geometric correction treats it as an
        # angle?? double check
        spillover = (
            parameters.depth * np.tan(np.abs(parameters.phase_steering))
            - (parameters.width - parameters.aperture_width) / 2
        )
        return np.clip(parameters.aperture_width - np.clip(spillover, 0, None), 0, None)

    def gain(
        self,
        k: NDArray_3xN | NDArray_3,
        parameters: PhasedFiniteCylindricalParabolaParams,
    ) -> NDArray_N | float:
        theta, phi = local_to_pointing(k, parameters)
        return self.gain_tf(theta, phi, parameters)

    def gain_tf(
        self,
        theta: NDArray_N | float,
        phi: NDArray_N | float,
        parameters: PhasedFiniteCylindricalParabolaParams,
    ) -> NDArray_N | float:
        """Calculate gain in the frame rotated to the aperture plane.

        Parameters
        ----------
        theta : numpy.ndarray
            The below-axis angle. When elevation < 90, positive theta tends
            towards the horizon, and negative theta towards zenith.
        phi : numpy.ndarray
            The off-axis angle. When looking out along boresight with the
            azimuth direction straight ahead, positive phi is to your right,
            negative phi to your left.
        params : dict
            The parameters to use for gain calculation.

        """
        wavelength = scipy.constants.c / parameters.frequency
        phase_steering = parameters.phase_steering
        w_eff = self._effective_width(parameters)

        if self.peak_gain is None:
            g0 = self.normalize(parameters)
        else:
            g0 = self.peak_gain

        # y = longitudinal angle (i.e. parallel to el.axis), 0 = boresight, radians
        # x = transverse angle, 0 = boresight, radians

        # sinc component (transverse)
        x = w_eff / wavelength * (np.sin(phi) - phase_steering)

        # sinc component (longitudinal)
        y = parameters.height / wavelength * np.sin(theta)

        # sinc fn. (= field), NB: np.sinc includes pi !!
        g = np.sinc(x) * np.sinc(y) * (w_eff / parameters.aperture_width)

        # NB! This factor of cos(phi) is NOT geometric foreshortening --
        # It is instead a crude model for element (i.e., dipole) gain!
        g *= np.cos(phi)

        g = g * g  # sinc^2 fn. (= power)

        return g * g0

    def _nominal_phase_steering(self, phi, degrees=False):
        """
        For a desired pointing `phi`, compute the phase gradient that
        places the maximum of the array factor at `phi`.

        We know the azimuthal gain pattern `G(phi)` for a nominal phase
        steering angle `phi0`; it is given by

            G(phi) = sinc(w_eff / lambda * (sin(phi) - phi0))

        So the pattern has a peak when the argument to `sinc` is zero, ie., at

            phi0 = sin(phi)

        or

            phi = arcsin(phi0)

        """
        if degrees:
            phi = np.radians(phi)
        assert np.all(np.abs(phi) <= np.pi / 2), f"cannot steer past the horizon {np.abs(phi)}"

        phi0 = np.sin(phi)
        return phi0
