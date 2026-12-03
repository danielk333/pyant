"""Useful coordinate related functions."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d as mpl3d
import numpy as np
import spacecoords.spherical as sph
from matplotlib import animation
from matplotlib.colors import BoundaryNorm
from matplotlib.projections.polar import PolarAxes
from matplotlib.ticker import MaxNLocator

from . import utils
from .beam import Beam
from .types import NDArray_2, NDArray_3, NDArray_3xN, NDArray_3xNxM, P, Parameters


def add_circle(
    ax: plt.Axes,
    c: Sequence[float] | NDArray_2,
    r: float,
    fmt: str = "k--",
    *args: Any,
    **kw: Any,
) -> None:
    th = np.linspace(0, 2 * np.pi, 180)
    ax.plot(c[0] + r * np.cos(th), c[1] + r * np.sin(th), fmt, *args, **kw)


def antenna_configuration(
    antennas: list[NDArray_3xN] | NDArray_3xNxM,
    ax: plt.Axes | mpl3d.Axes3D | None = None,
    color: str | None = None,
    z_axis: bool = True,
    scatter: bool = True,
    size: float = 1.0,
    figsize: tuple[float | int, float | int] = (15, 7),
) -> tuple[plt.Figure | None, plt.Axes]:
    """Plot the 3d antenna positions"""
    if ax is None:
        fig = plt.figure(figsize=figsize)
        if z_axis:
            ax = fig.add_subplot(111, projection="3d")
        else:
            ax = fig.add_subplot(111)
    else:
        fig = None

    if isinstance(antennas, list):
        stacked_antennas = np.concatenate(antennas, axis=1)
    else:
        stacked_antennas = antennas.reshape(3, -1)

    if z_axis:
        ax.plot(
            stacked_antennas[0, :],
            stacked_antennas[1, :],
            stacked_antennas[2, :],
            ".",
            c=color,
        )
    else:
        if scatter:
            ax.scatter(
                stacked_antennas[0, :],
                stacked_antennas[1, :],
                s=size,
                c=color,
            )
        else:
            ax.plot(
                stacked_antennas[0, :],
                stacked_antennas[1, :],
                ".",
                c=color,
            )
    ax.set_title("Antennas")
    ax.set_xlabel("X-position [m]")
    ax.set_ylabel("Y-position [m]")
    if z_axis:
        ax.set_zlabel("Z-position [m]")  # type: ignore

    return fig, ax


def gains(
    beams: list[Beam],
    params: list[Parameters],
    resolution: int = 1000,
    min_elevation: float = 0.0,
    max_elevation: float = 90.0,
    alpha: float = 1,
    legends: list[str] | None = None,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure | None, plt.Axes, list[plt.Line2D]]:
    """Plot the gain of a list of beam patterns as a function of elevation at
    `0^\\circ` degrees azimuth.

    Parameters
    ----------
    resolution
        Number of points to divide the set elevation range into.
    min_elevation
        Minimum elevation in degrees
    max_elevation
        Maximum elevation in degrees
    alpha
        The alpha with which to draw the curves
    legends
        Labels to put on each curve

    Returns
    -------
        Returns the matplotlib figure, axis and list of drawn lines
    """

    if ax is None:
        fig = plt.figure(figsize=(15, 7))
        ax = fig.add_subplot(111)
    else:
        fig = None

    theta = np.linspace(min_elevation, max_elevation, num=resolution)
    k_ang = np.zeros((3, resolution), dtype=np.float64)
    k_ang[1, :] = theta
    k_ang[2, :] = 1.0
    k = sph.sph_to_cart(k_ang, degrees=True)

    S = np.zeros((resolution, len(beams)))
    for bind, (beam, param) in enumerate(zip(beams, params, strict=False)):
        S[:, bind] = beam.gain(k, param)
    lns = []
    for bind in range(len(beams)):
        lg = legends[bind] if legends is not None else None
        (ln,) = ax.plot(90 - theta, np.log10(S[:, bind]) * 10.0, alpha=alpha, label=lg)
        lns.append(ln)
    if legends is not None:
        ax.legend()

    ax.set_xlabel("Zenith angle [deg]")
    ax.tick_params(axis="both")
    ax.set_ylabel("Gain [dB]")
    ax.set_title("Gain patterns")

    return fig, ax, lns


def gain_surface(
    beam: Beam,
    param: Parameters,
    resolution: int = 201,
    min_elevation: float = 0.0,
    render_resolution: int | None = None,
    clip_low_dB: bool = True,
    ax: plt.Axes | None = None,
    label: str | None = None,
    centered: bool = True,
    cmap: plt.Colormap | None = None,
) -> tuple[plt.Figure | None, plt.Axes, mpl3d.art3d.Patch3DCollection]:
    """Creates a 3d plot of the beam-patters as a function of azimuth and
    elevation in terms of wave vector ground projection coordinates.

    Parameters
    ----------
    resolution
        Number of points to devide the wave vector x and y
        component range into, total number of caluclation points is the square of this number.
    min_elevation
        Minimum elevation in degrees, elevation range
        is from this number to `90^\\circ`. This number defines the half
        the length of the square that the gain is calculated over, i.e. `\\cos(el_{min})`.
    label
        Adds this to plot title
    centered
        Choose if plot is centered on pointing direction (:code:`True`) or zenith (:code:`False`)
    clip_low_dB
        If `True` set all gains below 0 dB to 0 dB

    Returns
    -------
    tuple(Figure, Axis, surface)
        Returns the matplotlib figure, axis and drawn surface

    """
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = None

    if not isinstance(beam, Beam):
        raise TypeError(f"Can only plot Beam, not '{type(beam)}'")
    if param.size() is not None:
        raise ValueError("Can only plot a beam with scalar parameters")
    if "pointing" not in param.keys:
        pointing = np.array([0, 0, 1], dtype=np.float64)
    else:
        pointing = param.pointing  # type: ignore

    cmin = np.cos(np.radians(min_elevation))
    S, K, k, inds, _, _ = utils.compute_k_grid(pointing, resolution, centered, cmin)

    S[inds] = beam.gain(k[:, inds], param)
    S = S.reshape(resolution, resolution)

    with np.errstate(divide="ignore", invalid="ignore"):
        SdB = np.log10(S) * 10.0

    if cmap is None:
        cmap = plt.get_cmap("plasma")

    rend_count = resolution if render_resolution is None else render_resolution

    if clip_low_dB:
        SdB[SdB < 0] = 0
    else:
        SdB[~np.isfinite(SdB)] = np.nan

    surf = ax.plot_surface(  # type: ignore
        K[:, :, 0],
        K[:, :, 1],
        SdB,
        cmap=cmap,
        linewidth=0,
        antialiased=False,
        vmin=0 if clip_low_dB else np.nanmin(SdB),
        vmax=np.nanmax(SdB),
        rcount=rend_count,
        ccount=rend_count,
    )

    tit = "Gain pattern"
    if label:
        tit += " " + label
    ax.set_title(tit)

    ax.set_xlabel("kx [1]")
    ax.set_ylabel("ky [1]")
    ax.set_zlabel("Gain [dB]")  # type: ignore
    return fig, ax, surf


def polarization_heatmap(
    beam: Beam,
    param: Parameters,
    k: NDArray_3,
    resolution: int = 201,
    levels: int = 20,
    ax: plt.Axes | None = None,
    label: str | None = None,
    cmap: plt.Colormap | None = None,
) -> tuple[plt.Figure | None, plt.Axes, mpl.collections.QuadMesh]:
    """Creates a heatmap of the gain in the given direction as a function of polarization"""
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = None

    if not isinstance(beam, Beam):
        raise TypeError(f"Can only plot Beam, not '{type(beam)}'")

    if param.size() is not None:
        raise ValueError("Can only plot a beam with scalar parameters")
    if "polarization" not in param.keys:
        raise ValueError("Beam parameters must include polarization")
    jones_vecs, thxmat, thymat = utils.compute_j_grid(resolution)

    g = np.zeros((jones_vecs.shape[1],), dtype=np.float64)
    param_c = param.copy()
    for ind in range(jones_vecs.shape[1]):
        param_c.polarization = jones_vecs[:, ind]  # type: ignore[attr-defined]
        g[ind] = beam.gain(k, param_c)
    gain = g.reshape(resolution, resolution)

    with np.errstate(divide="ignore", invalid="ignore"):
        gdB = np.log10(gain) * 10.0

    if cmap is None:
        cmap = plt.get_cmap("plasma")

    if levels is None:
        conf = ax.pcolormesh(np.degrees(thxmat), np.degrees(thymat), gdB, cmap=cmap, vmin=0)
    else:
        # Recipe at
        # https://matplotlib.org/3.1.3/gallery/images_contours_and_fields/pcolormesh_levels.html
        finite = gdB[np.isfinite(gdB)]
        bins = MaxNLocator(nbins=levels).tick_values(finite.min(), finite.max())
        norm = BoundaryNorm(bins, ncolors=cmap.N, clip=True)
        conf = ax.pcolormesh(np.degrees(thxmat), np.degrees(thymat), gdB, cmap=cmap, norm=norm)

    ax.axis("scaled")
    ax.set_clip_box(ax.bbox)

    ax.set_xlabel("Jones theta_x [deg]")
    ax.set_ylabel("Jones theta_y [deg]")

    cbar = plt.colorbar(conf, ax=ax)
    cbar.ax.set_ylabel("Gain [dB]")
    tit = f"Gain for k=({k[0]:.2f},{k[1]:.2f},{k[2]:.2f}) as a function of polarization"
    if label:
        tit += " " + label
    ax.set_title(tit)

    return fig, ax, conf


def gain_heatmap(
    beam: Beam,
    param: Parameters,
    resolution: int = 201,
    min_elevation: float = 0.0,
    levels: int = 20,
    cbar_min: float | None = None,
    cbar_max: float | None = None,
    ax: plt.Axes | None = None,
    label: str | None = None,
    centered: bool = True,
    cmap: plt.Colormap | None = None,
) -> tuple[plt.Figure | None, plt.Axes, mpl.collections.QuadMesh]:
    """Creates a heatmap of the beam-patterns as a function of azimuth and
    elevation in terms of wave vector ground projection coordinates.

    # todo update docstring

    Parameters
    ----------
    beam
        Beam to plot
    resolution
        Number of points to devide the wave vector x and y
        component range into, total number of caluclation points is the square of this number.
    min_elevation
        Minimum elevation in degrees, elevation range
        is from this number to :math:`90^\\circ`. This number defines the half
        the length of the square that the gain is calculated over, i.e. :math:`\\cos(el_{min})`.
    label
        Adds this to plot title
    centered
        Choose if plot is centered on pointing direction (:code:`True`) or zenith (:code:`False`)
    levels
        Number of levels in the contour plot.
    cbar_min
        The minimum color (in dB) shown in the colorbar
    cbar_max
        The maximum color (in dB) shown in the colorbar

    Returns
    -------
    tuple(Figure, Axis, pcolormesh)
        Returns the matplotlib figure, axis and drawn pcolormesh

    """

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = None

    if not isinstance(beam, Beam):
        raise TypeError(f"Can only plot Beam, not '{type(beam)}'")
    if param.size() is not None:
        raise ValueError("Can only plot a beam with scalar parameters")
    if "pointing" not in param.keys:
        pointing = np.array([0, 0, 1], dtype=np.float64)
    else:
        pointing = param.pointing  # type: ignore

    # We will draw a k-space circle centered on `pointing` with a radius of cos(min_elevation)
    cmin = np.cos(np.radians(min_elevation))
    S, K, k, inds, _, _ = utils.compute_k_grid(pointing, resolution, centered, cmin)

    S[inds] = beam.gain(k[:, inds], param)
    S = S.reshape(resolution, resolution)

    with np.errstate(divide="ignore", invalid="ignore"):
        SdB = np.log10(S) * 10.0

    if cmap is None:
        cmap = plt.get_cmap("plasma")

    if levels is None:
        conf = ax.pcolormesh(K[:, :, 0], K[:, :, 1], SdB, cmap=cmap, vmin=cbar_min, vmax=cbar_max)
    else:
        # Recipe at
        # https://matplotlib.org/3.1.3/gallery/images_contours_and_fields/pcolormesh_levels.html
        finite = SdB[np.isfinite(SdB)]
        vmin = finite.min() if cbar_min is None else cbar_min
        vmax = finite.max() if cbar_max is None else cbar_max
        bins = MaxNLocator(nbins=levels).tick_values(vmin, vmax)
        norm = BoundaryNorm(bins, ncolors=cmap.N, clip=True)
        conf = ax.pcolormesh(K[:, :, 0], K[:, :, 1], SdB, cmap=cmap, norm=norm)

    ax.axis("scaled")
    ax.set_clip_box(ax.bbox)

    add_circle(ax, [0, 0], 1.0, "--", linewidth=1, color="#c0c0c0")
    add_circle(ax, pointing[:2], cmin, "-.", linewidth=1, color="#c0c0c0")

    ax.set_xlabel("kx [1]")
    ax.set_ylabel("ky [1]")

    cbar = plt.colorbar(conf, ax=ax)
    cbar.ax.set_ylabel("Gain [dB]")
    tit = "Gain pattern"
    if label:
        tit += " " + label
    ax.set_title(tit)

    return fig, ax, conf


def gain_heatmap_polar(
    beam: Beam,
    param: Parameters,
    resolution: int = 201,
    min_elevation: float = 0.0,
    levels: int | None = 20,
    cbar_min: float | None = None,
    cbar_max: float | None = None,
    ax: plt.Axes | None = None,
    label: str | None = None,
    centered: bool = True,
    cmap: plt.Colormap | None = None,
) -> tuple[plt.Figure | None, plt.Axes, mpl.collections.QuadMesh]:
    """Plot gain on polar axes using angular distance from the plot centre.

    Parameters
    ----------
    beam, param
        Beam model and scalar parameters used to evaluate gain.
    resolution
        Number of radial and azimuthal cells (resolution squared evaluations).
    min_elevation
        Minimum elevation in the plot-centred frame, in degrees, in [0, 90).
        The radial extent is 90 - min_elevation degrees. For example, 80
        displays directions within 10 degrees of the centre.
    centered
        Centre on param.pointing when True, or zenith when False. Parameters
        without a pointing direction use zenith. Directions below the local
        horizon are masked in either case.
    levels
        Number of colour intervals, or None for a continuous colour scale.
    cbar_min, cbar_max
        Colour scale bounds in dB; omitted bounds are inferred from finite gains.
    ax
        Existing Matplotlib polar axes, or None to create a figure.
    label
        Optional suffix for the plot title.
    cmap
        Colour map; defaults to plasma.

    Notes
    -----
    Radius is angular separation in degrees, not projected wave-vector length.
    Polar azimuth increases clockwise from north. For an off-zenith centre,
    zero azimuth follows the projection of local north onto its tangent plane
    (local east is used when the centre is parallel to north).

    Returns
    -------
    tuple(Figure, Axis, pcolormesh)
        Figure (None for supplied axes), polar axes and gain mesh.
    """
    if not isinstance(beam, Beam):
        raise TypeError(f"Can only plot Beam, not '{type(beam)}'")
    if param.size() is not None:
        raise ValueError("Can only plot beam with scalar parameters")
    if not isinstance(resolution, (int, np.integer)) or resolution < 2:
        raise ValueError("resolution must be an integer of at least 2")
    if not np.isfinite(min_elevation) or not 0 <= min_elevation < 90:
        raise ValueError("min_elevation must be in [0, 90) degrees")
    if levels is not None and (not isinstance(levels, (int, np.integer)) or levels < 1):
        raise ValueError("levels must be a positive integer or None")
    if ax is not None and ax.name != "polar":
        raise ValueError("ax must be a polar axes")

    centre = np.array([0.0, 0.0, 1.0])
    if centered and "pointing" in param.keys:
        centre = np.asarray(param.pointing, dtype=np.float64).copy()  # type: ignore[attr-defined]
    length = np.linalg.norm(centre)
    if centre.shape != (3,) or not np.all(np.isfinite(centre)) or length == 0:
        raise ValueError("pointing must be a finite, nonzero three-vector")
    centre /= length
    north = np.array([0.0, 1.0, 0.0])
    north -= np.dot(north, centre) * centre
    if np.linalg.norm(north) < 1e-12:
        north = np.array([1.0, 0.0, 0.0])
        north -= np.dot(north, centre) * centre
    north /= np.linalg.norm(north)
    east = np.cross(north, centre)

    # Explicit cell edges avoid gaps or interpolation across the azimuth seam.
    az_edges = np.linspace(0, 2 * np.pi, resolution + 1)
    r_edges = np.linspace(0, 90 - min_elevation, resolution + 1)
    az_grid, radius_grid = np.meshgrid(
        (az_edges[:-1] + az_edges[1:]) / 2,
        np.radians((r_edges[:-1] + r_edges[1:]) / 2),
    )
    az, radius = az_grid.ravel(), radius_grid.ravel()
    k = centre[:, None] * np.cos(radius) + np.sin(radius) * (
        north[:, None] * np.cos(az) + east[:, None] * np.sin(az)
    )
    visible = k[2] >= 0
    gain = np.full(resolution**2, np.nan)
    if np.any(visible):
        gain[visible] = beam.gain(k[:, visible], param)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain_db = 10 * np.log10(gain)
    finite = gain_db[np.isfinite(gain_db)]
    if finite.size == 0:
        raise ValueError("No finite gains above the horizon in the requested region")
    vmin = finite.min() if cbar_min is None else cbar_min
    vmax = finite.max() if cbar_max is None else cbar_max
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin > vmax:
        raise ValueError("Colour bounds must be finite with cbar_min <= cbar_max")
    cmap = plt.get_cmap("plasma") if cmap is None else cmap
    norm = None
    if levels is not None:
        bins = MaxNLocator(nbins=levels).tick_values(vmin, vmax)
        norm = BoundaryNorm(bins, ncolors=cmap.N, clip=True)

    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    else:
        fig = None
    ax = cast(PolarAxes, ax)
    ax.grid(False)
    conf = ax.pcolormesh(
        az_edges,
        r_edges,
        np.ma.masked_invalid(gain_db.reshape(resolution, resolution)),
        shading="flat",
        cmap=cmap,
        norm=norm,
        vmin=vmin if norm is None else None,
        vmax=vmax if norm is None else None,
    )
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, r_edges[-1])
    ax.set_ylabel("Angular distance from centre [deg]", labelpad=30)
    ax.grid(True, color="#c0c0c0", linewidth=0.5)
    cbar = plt.colorbar(conf, ax=ax)
    cbar.ax.set_ylabel("Gain [dB]")
    ax.set_title("Gain pattern" + (" " + label if label else ""))
    return fig, ax, conf


def hemisphere_plot(
    func: Callable,
    plotfunc: Callable | str,
    preproc: str | None = "dbp",
    f_args: Sequence[Any] = (),
    f_kw: Mapping[str, Any] | None = None,
    p_args: Sequence[Any] = (),
    p_kw: Mapping[str, Any] | None = None,
    resolution: int = 201,
    ax: plt.Axes | None = None,
    min_elevation: float = 0.0,
    centered: NDArray_3 | None = None,
) -> tuple[plt.Figure | None, plt.Axes, mpl.collections.QuadMesh]:
    """
    Create a hemispherical plot of some function of pointing direction

    Parameters
    ----------
    func
        Some function that maps from a pointing vector in the upper hemisphere to a scalar
    plotfunc
        a function with call signature like `contourf` or
        `pcolormesh`, i.e.  plotfunc(xval, yval, zval, *args, **kw)
    f_args
        extra arguments to `func`
    f_kw
        extra keyword arguments to `func`
    p_args
        extra arguments to `plotfunc`
    p_kw
        extra keyword arguments to `plotfunc`
    resolution
        Number of points to divide the wave vector x and y
        components into, total number of calculation points is the
        square of this number.
    plot_axis
        Axis in which to make the plot.
        If not given, one will be created in a new figure window
    preproc
        Use "abs" for magnitude, "dba" for amplitude in dB, "dbp" for power in dB,
        or None for raw values.

    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = None

    # We will draw a k-space circle centered on `pointing` with a radius of cos(min_elevation)
    if centered is None:
        pointing = np.array([0.0, 0.0, 1.0])
    else:
        pointing = centered

    # We will draw a k-space circle centered on `pointing` with a radius of cos(min_elevation)
    cmin = np.cos(np.radians(min_elevation))
    S, K, k, inds, _, _ = utils.compute_k_grid(pointing, resolution, centered is not None, cmin)
    plotfunc_ = getattr(ax, plotfunc) if isinstance(plotfunc, str) else plotfunc
    values = np.asarray(func(k[:, inds], *f_args, **(f_kw or {}))).ravel()
    if preproc == "abs":
        values = np.abs(values)
    elif preproc == "dba":
        with np.errstate(divide="ignore", invalid="ignore"):
            values = 20 * np.log10(np.abs(values))
    elif preproc == "dbp":
        with np.errstate(divide="ignore", invalid="ignore"):
            values = 10 * np.log10(values)
    elif preproc not in (None, "none"):
        raise ValueError(f"Unknown preprocessor {preproc!r}")
    S = S.astype(np.result_type(S, values))
    S[inds] = values
    hh = plotfunc_(
        K[:, :, 0], K[:, :, 1], S.reshape(resolution, resolution), *p_args, **(p_kw or {})
    )
    ax.axis("scaled")

    return fig, ax, hh


def gain_heatmap_movie(
    beam: Beam[P],
    param: P,
    iterable: Iterable[int],
    param_update: Callable[[P, int], P],
    resolution: int = 201,
    min_elevation: float = 0.0,
    levels: int = 20,
    label: str | None = None,
    centered: bool = True,
    cmap: plt.Colormap | None = None,
    plot_update: (
        Callable[
            [plt.Figure, plt.Axes, mpl.collections.QuadMesh],
            tuple[plt.Figure, plt.Axes, mpl.collections.QuadMesh],
        ]
        | None
    ) = None,
    fps: int = 20,
    blit: bool = True,
) -> tuple[plt.Figure, plt.Axes, mpl.collections.QuadMesh, animation.FuncAnimation]:
    """
    Animates a movie of a heatmap
    """

    fig, ax, mesh = gain_heatmap(
        beam,
        param,
        resolution=resolution,
        min_elevation=min_elevation,
        levels=levels,
        label=label,
        centered=centered,
        cmap=cmap,
    )
    if fig is None:
        raise TypeError("Need a figure handle")

    if "pointing" not in param.keys:
        pointing = np.array([0, 0, 1], dtype=np.float64)
    else:
        pointing = param.pointing  # type: ignore

    cmin = np.cos(np.radians(min_elevation))
    samples, _, k, inds, _, _ = utils.compute_k_grid(pointing, resolution, centered, cmin)

    def run(it: int) -> list[mpl.collections.QuadMesh]:
        new_param = param_update(param, it)
        samples[inds] = np.asarray(beam.gain(k[:, inds], new_param)).ravel()
        S = samples.reshape(resolution, resolution)

        old = np.seterr(invalid="ignore")
        SdB = np.log10(S) * 10.0
        np.seterr(**old)
        mesh.update({"array": SdB.ravel()})

        if plot_update is not None:
            _, _, updated_mesh = plot_update(fig, ax, mesh)
            return [updated_mesh]

        return [mesh]

    ani = animation.FuncAnimation(
        fig,
        run,
        iterable,
        blit=blit,
        interval=1.0e3 / float(fps),
        repeat=True,
    )

    return fig, ax, mesh, ani
