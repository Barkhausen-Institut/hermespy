# -*- coding: utf-8 -*-

from __future__ import annotations
from enum import IntEnum
from typing import Literal, Type
from typing_extensions import override

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from scipy.constants import speed_of_light
from scipy.interpolate import bisplrep, bisplev

from hermespy.core import (
    DeserializationProcess,
    PlotVisualization,
    Serializable,
    SerializationProcess,
    QuadMeshVisualization,
    VisualizableAttribute,
    VAT,
)

__author__ = "Jan Adler"
__copyright__ = "Copyright 2026, Barkhausen Institut gGmbH"
__credits__ = ["Jan Adler"]
__license__ = "AGPLv3"
__version__ = "1.6.0"
__maintainer__ = "Jan Adler"
__email__ = "jan.adler@barkhauseninstitut.org"
__status__ = "Prototype"


class CubeAngleDimension(IntEnum):
    """Radar cube dimension identifiers for both angular dimensions."""

    AZIMUTH = 0
    ZENITH = 1


class CubeDimension(IntEnum):
    """Radar cube dimension identifiers for all dimensions, including angular, range, and velocity."""

    AZIMUTH = CubeAngleDimension.AZIMUTH
    ZENITH = CubeAngleDimension.ZENITH
    VELOCITY = 2
    RANGE = 3


class _RangePlot(VisualizableAttribute[PlotVisualization]):
    """Visualizable attribute for plotting a range-power profiles."""

    __cube: RadarCube

    def __init__(self, cube: RadarCube) -> None:
        self.__cube = cube

    @property
    def title(self) -> str:
        return "Radar Range-Power Profile"

    def _prepare_visualization(
        self, figure: Figure | None, axes: VAT, scale: Literal["lin", "log"] = "log", **kwargs
    ) -> PlotVisualization:

        _ax: Axes = axes[0, 0]
        _ax.set_xlabel("Range [m]")
        _ax.set_ylabel("Power")

        range_profile = np.sum(self.__cube.data, axis=(0, 1, 2), keepdims=False)
        lines = np.empty((1, 1), dtype=np.object_)
        if scale == "lin":
            lines[0, 0] = _ax.plot(self.__cube.range_bins, range_profile)

        elif scale == "log":
            lines[0, 0] = _ax.semilogy(self.__cube.range_bins, range_profile)

        return PlotVisualization(figure, axes, lines)

    def _update_visualization(self, visualization: PlotVisualization, **kwargs) -> None:
        range_profile = np.sum(self.__cube.data, axis=(0, 1, 2), keepdims=False)
        visualization.lines[0, 0][0].set_ydata(range_profile)


class _VelocityPlot(VisualizableAttribute[PlotVisualization]):

    __cube: RadarCube

    def __init__(self, cube: RadarCube) -> None:
        self.__cube = cube

    @property
    def title(self) -> str:
        return "Radar Velocity-Power Profile"

    def _prepare_visualization(
        self, figure: Figure | None, axes: VAT, scale: Literal["lin", "log"] = "log", **kwargs
    ) -> PlotVisualization:

        _ax: Axes = axes[0, 0]
        _ax.set_xlabel("Velocity [m/s]")
        _ax.set_ylabel("Power")

        velocity_profile = np.sum(self.__cube.data, axis=(0, 1, 3), keepdims=False)
        lines = np.empty((1, 1), dtype=np.object_)
        if scale == "lin":
            lines[0, 0] = _ax.plot(self.__cube.velocity_bins, velocity_profile)

        elif scale == "log":
            lines[0, 0] = _ax.semilogy(self.__cube.velocity_bins, velocity_profile)

        return PlotVisualization(figure, axes, lines)

    def _update_visualization(self, visualization: PlotVisualization, **kwargs) -> None:
        velocity_profile = np.sum(self.__cube.data, axis=(CubeDimension.AZIMUTH, CubeDimension.ZENITH, CubeDimension.RANGE), keepdims=False)
        visualization.lines[0, 0][0].set_ydata(velocity_profile)


class _RangeVelocityPlot(VisualizableAttribute[QuadMeshVisualization]):
    """Visualizable attribute for plotting range-velocity profiles."""

    __cube: RadarCube

    def __init__(self, cube: RadarCube) -> None:
        self.__cube = cube

    @property
    def title(self) -> str:
        return "Radar Range-Doppler Profile"

    def _prepare_visualization(
        self,
        figure: Figure | None,
        axes: VAT,
        scale: Literal["frequency", "velocity"] | None = None,
        **kwargs,
    ) -> QuadMeshVisualization:

        _ax: Axes = axes[0, 0]

        if scale is None:
            _scale = "velocity" if self.__cube.carrier_frequency > 0 else "frequency"
        else:
            _scale = scale

        # Compute velocity axis bins depending on the scale
        velocity_axis = (
            self.__cube.velocity_bins if _scale == "velocity" else self.__cube.doppler_bins
        )

        _ax.set_xlabel("Range [m]")
        _ax.set_ylabel("Doppler [Hz]" if _scale == "frequency" else "Velocity [m/s]")

        range_velocity_profile = np.abs(np.sum(self.__cube.data, axis=(0, 1), keepdims=False))
        range_velocity_profile -= np.min(range_velocity_profile)
        range_velocity_profile /= np.max(range_velocity_profile)

        mesh = _ax.pcolormesh(
            self.__cube.range_bins, velocity_axis, range_velocity_profile, shading="auto"
        )
        return QuadMeshVisualization(figure, axes, mesh)

    def _update_visualization(self, visualization: QuadMeshVisualization, **kwargs) -> None:
        range_velocity_profile = np.abs(np.sum(self.__cube.data, axis=(0, 1), keepdims=False))
        range_velocity_profile -= np.min(range_velocity_profile)
        range_velocity_profile /= np.max(range_velocity_profile)
        visualization.mesh.update({'array': range_velocity_profile})


class _AnglePlot(VisualizableAttribute[QuadMeshVisualization]):

    __cube: RadarCube

    def __init__(self, cube: RadarCube) -> None:
        self.__cube = cube

    @property
    @override
    def title(self) -> str:
        return "Angle Power Profile"

    @override
    def _prepare_visualization(
        self, figure: Figure | None, axes: VAT, **kwargs
    ) -> QuadMeshVisualization:
        _ax: Axes = axes[0, 0]
        _ax.grid(True)
        _ax.set_xlabel("Azimuth")
        _ax.set_ylabel("Zenith")

        default_data = np.zeros((91, 360))
        default_data[0, 0] = 1
        mesh = _ax.pcolormesh(
            np.arange(360), np.arange(91), default_data, shading="auto", norm="linear", linewidth=0
        )
        return QuadMeshVisualization(figure, axes, mesh)

    @override
    def _update_visualization(self, visualization: QuadMeshVisualization, **kwargs) -> None:
        azimuths, zeniths = np.meshgrid(
            np.rad2deg(self.__cube.azimuth_bins),
            np.rad2deg(self.__cube.zenith_bins),
            indexing="ij",
        )
        angle_profile = np.sum(self.__cube.data, axis=(2, 3), keepdims=False).flatten()

        splines = bisplrep(
            azimuths.flatten(), zeniths.flatten(), angle_profile, kx=1, ky=1, quiet=True
        )
        interpolated_image = bisplev(np.arange(360), np.arange(91), splines)

        interpolated_image -= interpolated_image.min()
        if interpolated_image.max() > 0:
            interpolated_image /= interpolated_image.max()

        visualization.mesh.set_array(interpolated_image.T)


class _RangeAnglePlot(VisualizableAttribute[QuadMeshVisualization]):

    __cube: RadarCube

    def __init__(self, cube: RadarCube) -> None:
        self.__cube = cube

    @property
    @override
    def title(self) -> str:
        return "Range-Angle Power Profile"

    @override
    def _prepare_visualization(
        self,
        figure: Figure | None,
        axes: VAT,
        angle_dimension: str | CubeAngleDimension = CubeAngleDimension.AZIMUTH,
        shading: Literal["nearest", "gouraud"] = "gouraud",
        **kwargs,
    ) -> QuadMeshVisualization:
        _ax: Axes = axes.flat[0]
        _angle_dimension = CubeAngleDimension[angle_dimension.upper()] if isinstance(angle_dimension, str) else angle_dimension
        angles = (
            self.__cube.azimuth_bins if _angle_dimension == CubeAngleDimension.AZIMUTH else self.__cube.zenith_bins
            )

        test_data = np.zeros((angles.size, self.__cube.range_bins.size), dtype=np.float64)
        test_data[0, 0] = 1.0

        X = np.outer(np.cos(angles), self.__cube.range_bins)
        Y = np.outer(np.sin(angles), self.__cube.range_bins)
        mesh = _ax.pcolormesh(
            X, Y, test_data, shading=shading, edgecolors=None,
        )

        _ax.set_xlabel("X [m]") if _angle_dimension == CubeAngleDimension.AZIMUTH else _ax.set_xlabel("X [m]")
        _ax.set_ylabel("Y [m]") if _angle_dimension == CubeAngleDimension.AZIMUTH else _ax.set_ylabel("Z [m]")

        return QuadMeshVisualization(figure, axes, mesh)

    @override
    def _update_visualization(
        self,
        visualization: QuadMeshVisualization,
        angle_dimension: str | CubeAngleDimension = CubeAngleDimension.AZIMUTH,
        **kwargs,
    ) -> None:
        _angle_dimension = CubeAngleDimension[angle_dimension.upper()] if isinstance(angle_dimension, str) else angle_dimension
        range_angle_profile = np.sum(self.__cube.data, axis=(1-_angle_dimension.value, CubeDimension.VELOCITY), keepdims=False)

        range_angle_profile -= range_angle_profile.min()
        if range_angle_profile.max() > 0:
            range_angle_profile /= range_angle_profile.max()

        visualization.mesh.set_array(range_angle_profile)


class RadarCube(Serializable):
    """A representation of raw radar image samples."""

    __data: np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]]
    __azimuth_bins: np.ndarray[tuple[int], np.dtype[np.float64]]
    __zenith_bins: np.ndarray[tuple[int], np.dtype[np.float64]]
    __doppler_bins: np.ndarray[tuple[int], np.dtype[np.float64]]
    __range_bins: np.ndarray[tuple[int], np.dtype[np.float64]]
    __carrier_frequency: float

    __range_plot: _RangePlot
    __velocity_plot: _VelocityPlot
    __range_velocity_plot: _RangeVelocityPlot
    __range_angle_plot: _RangeAnglePlot
    __angle_plot: _AnglePlot

    def __init__(
        self,
        data: np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]],
        azimuth_bins: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None,
        zenith_bins: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None,
        doppler_bins: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None,
        range_bins: np.ndarray[tuple[int], np.dtype[np.float64]] | None = None,
        carrier_frequency: float = 0.0,
    ) -> None:
        """
        Args:

            data:
                Raw radar cube data.
                Four-dimensional real-valued numpy tensor :math:`\\mathbb{R}^{A \\times Z \\times D \\times R}`, where
                :math:`A` denotes the number of discrete azimuth of arrival bins,
                :math:`Z` denotes the number of discrete zenith of arrival bins,
                :math:`D` denotes the number of discrete doppler frequency bins,
                and :math:`R` denotes the number of discrete range bins.

            azimuth_bins:
                Numpy vector specifying the represented discrete azimuth of arrival bins in radians.
                Must be of dimension :math:`\\mathbb{R}^{A}` and in ascending order.

            zenith_bins:
                Numpy vector specifying the represented discrete zenith of arrival bins in radians.
                Must be of dimension :math:`\\mathbb{R}^{Z}` and in ascending order.

            doppler_bins:
                Numpy vector specifying the represented discrete doppler frequency shift bins in Hz.
                Must be of dimension :math:`\\mathbb{R}^{D}` and in ascending order.

            range_bins:
                Numpy vector specifying the represented discrete range bins in :math:`\\mathrm{m}`.
                Must be of dimension :math:`\\mathbb{R}^{R}` and in ascending order.

            carrier_frequency:
                Central carrier frequency of the radar in Hz.
                Zero by default.

        Raises:

            ValueError:
                If the argument numpy arrays have unexpected dimensions or if their dimensions don't match.
        """

        if data.ndim != 4:
            raise ValueError(
                f"Cube data must be a four-dimensional numpy tensor (has {data.ndim} dimensions)"
            )

        # Infer azimuth bins
        if azimuth_bins is None:
            if data.shape[0] == 1:
                azimuth_bins = np.array([0], dtype=np.float64)

            else:
                raise ValueError("Can't infer azimuth bins from data cube")

        # Infer zenith bins
        if zenith_bins is None:
            if data.shape[1] == 1:
                zenith_bins = np.array([0], dtype=np.float64)

            else:
                raise ValueError("Can't infer zenith bins from data cube")

        # Infer velocity bins
        if doppler_bins is None:
            if data.shape[2] == 1:
                doppler_bins = np.array([0], dtype=np.float64)

            else:
                raise ValueError("Can't infer velocity bins from data cube")

        # Infer range bins
        range_bins = (
            np.arange(data.shape[3], dtype=np.float64) if range_bins is None else range_bins
        )

        # Assert the bin dimensions
        if azimuth_bins.shape != (data.shape[0],):
            raise ValueError("Data cube azimuth dimension does not match azimuth bins")

        if zenith_bins.shape != (data.shape[1],):
            raise ValueError("Data cube zenith dimension does not match zenith bins")

        if data.shape[2] != len(doppler_bins):
            raise ValueError("Data cube velocity/doppler dimension does not match doppler bins")

        if data.shape[3] != len(range_bins):
            raise ValueError("Data cube range dimension does not match range bins")

        if carrier_frequency < 0:
            raise ValueError(f"Carrier frequency must be non-negative (not {carrier_frequency})")

        # Ensure that all bin arrays are in ascending order
        if not np.all(np.diff(azimuth_bins) > 0):
            raise ValueError("Azimuth bins must be in ascending order")

        if not np.all(np.diff(zenith_bins) > 0):
            raise ValueError("Zenith bins must be in ascending order")

        if not np.all(np.diff(doppler_bins) > 0):
            raise ValueError("Doppler bins must be in ascending order")

        if not np.all(np.diff(range_bins) > 0):
            raise ValueError("Range bins must be in ascending order")

        self.__data = data
        self.__azimuth_bins = azimuth_bins
        self.__zenith_bins = zenith_bins
        self.__doppler_bins = doppler_bins
        self.__range_bins = range_bins
        self.__carrier_frequency = carrier_frequency

        self.__range_plot = _RangePlot(self)
        self.__velocity_plot = _VelocityPlot(self)
        self.__range_velocity_plot = _RangeVelocityPlot(self)
        self.__range_angle_plot = _RangeAnglePlot(self)
        self.__angle_plot = _AnglePlot(self)

    @classmethod
    def FromBeams(
        cls: Type[RadarCube],
        data: np.ndarray,
        beam_angles: np.ndarray,
        doppler_bins: np.ndarray | None = None,
        range_bins: np.ndarray | None = None,
        carrier_frequency: float = 0.0,
    ) -> RadarCube:
        """Create a radar cube from a flat list of beams.

        The cube's azimuth and zenith bins are the unique azimuths and zeniths of all beams in ascending order.
        Combinations of azimuth and zenith not covered by any beam are assigned zero power.
        If multiple beams share the same direction, the last one is selected.

        Args:

            data:
                Three-dimensional real-valued numpy tensor :math:`\\mathbb{R}^{N \\times B \\times C}`, where
                :math:`N` denotes the number of beams,
                :math:`B` denotes the number of discrete doppler frequency bins,
                and :math:`C` denotes the number of discrete range bins.

            beam_angles:
                Numpy matrix of dimension :math:`\\mathbb{R}^{N \\times 2}`,
                the second dimension denoting azimuth and zenith of each beam in radians, respectively.

            doppler_bins:
                See :class:`RadarCube`.

            range_bins:
                See :class:`RadarCube`.

            carrier_frequency:
                See :class:`RadarCube`.

        Returns: The initialized radar cube.

        Raises:

            ValueError: If the argument numpy arrays have unexpected dimensions or if their dimensions don't match.
        """

        if data.ndim != 3:
            raise ValueError(
                f"Beam data must be a three-dimensional numpy tensor (has {data.ndim} dimensions)"
            )

        if beam_angles.shape != (data.shape[0], 2):
            raise ValueError("Number of beams does not match the beam angles")

        # Round to be robust against numerical noise in the angles
        _, azimuth_beams, azimuth_indices = np.unique(
            beam_angles[:, 0].round(9), return_index=True, return_inverse=True
        )
        _, zenith_beams, zenith_indices = np.unique(
            beam_angles[:, 1].round(9), return_index=True, return_inverse=True
        )

        cube_data = np.zeros(
            (len(azimuth_beams), len(zenith_beams), *data.shape[1:]), dtype=data.dtype
        )
        for beam, azimuth_idx, zenith_idx in zip(data, azimuth_indices, zenith_indices):
            cube_data[azimuth_idx, zenith_idx] = beam

        return cls(
            cube_data,
            beam_angles[azimuth_beams, 0],
            beam_angles[zenith_beams, 1],
            doppler_bins,
            range_bins,
            carrier_frequency,
        )

    @property
    def data(self) -> np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]]:
        """Raw radar cube data.

        Four-dimensional real-valued numpy tensor :math:`\\mathbb{R}^{A \\times Z \\times D \\times R}`, where
        :math:`A` denotes the number of discrete azimuth of arrival bins,
        :math:`Z` denotes the number of discrete zenith of arrival bins,
        :math:`D` denotes the number of discrete doppler frequency bins,
        and :math:`R` denotes the number of discrete range bins.

        Returns: Radar cube numpy tensor.
        """

        return self.__data

    @property
    def azimuth_bins(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Discrete azimuth of arrival estimation bins.

        Returns:
            Numpy vector specifying the represented discrete azimuth bins in radians.
        """

        return self.__azimuth_bins

    @property
    def zenith_bins(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Discrete zenith of arrival estimation bins.

        Returns:
            Numpy vector specifying the represented discrete zenith bins in radians.
        """

        return self.__zenith_bins

    @property
    def doppler_bins(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Discrete doppler shift estimation bins.

        Returns:
            Numpy vector specifying the represented discrete doppler frequency bins in Hz.
        """

        return self.__doppler_bins

    @property
    def velocity_bins(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Discrete doppler estimation bins.

        Returns:
            Numpy vector specifying the represented discrete doppler velocity bins in :math:`\\mathrm{m/s}`.

        Raises:
            RuntimeError: If the carrier frequency is not specified.
        """

        if self.__carrier_frequency <= 0.0:
            raise RuntimeError("Carrier frequency not specified")

        return self.__doppler_bins * speed_of_light / self.__carrier_frequency

    @property
    def range_bins(self) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Discrete range estimation bins.


        Returns:
                Numpy vector specifying the represented discrete range bins in :math:`\\mathrm{m}`.
        """

        return self.__range_bins

    @property
    def carrier_frequency(self) -> float:
        """Central carrier frequency of the radar in Hz."""

        return self.__carrier_frequency

    @property
    def plot_range(self) -> _RangePlot:
        """Visualize the cube's range-power profile.

        Args:

            title:
                Plot title.

            scale:
                Plot the power axis in linear or logarithmic scale.
                If not specified, linear scaling is preferred.

        Returns: The generated line plot.
        """

        return self.__range_plot

    @property
    def plot_velocity(self) -> _VelocityPlot:
        """Visualize the cube's velocity-power profile.

        Args:

            title: Plot title.
            scale:
                Plot the power axis in linear or logarithmic scale.
                If not specified, linear scaling is preferred.

        Returns: The generated line plot.
        """

        return self.__velocity_plot

    @property
    def plot_range_velocity(self) -> _RangeVelocityPlot:
        """Visualize the cube's range-velocity profile.

        Args:

            title:
                Plot title.

            scale:
                Plot the velocity axis in frequency (Hz) or velocity units (m/s).
                If not specified, plotting in velocity is preferred, if the carrier frequency is known.

        Returns: The generated image plot.
        """

        return self.__range_velocity_plot

    @property
    def plot_range_angle(self) -> _RangeAnglePlot:
        """Visualize the cube's range-angle profile.

        Args:

            title:
                Plot title.

            scale:
                Plot the angle axis in degrees or radians.
                If not specified, plotting in degrees is preferred.

        Returns: The generated image plot.
        """

        return self.__range_angle_plot

    @property
    def plot_angles(self) -> _AnglePlot:
        """Visualize the cube's angle-power profile.

        Args:

            title:
                Plot title.

        Returns: The generated image plot.
        """

        return self.__angle_plot

    def normalize_power(self) -> None:
        """Normalize the represented power indicators to unit maximum."""

        self.__data = self.__data / self.__data.max()

    @override
    def serialize(self, process: SerializationProcess) -> None:
        process.serialize_array(self.__data, "data")
        process.serialize_array(self.__azimuth_bins, "azimuth_bins")
        process.serialize_array(self.__zenith_bins, "zenith_bins")
        process.serialize_array(self.__doppler_bins, "doppler_bins")
        process.serialize_array(self.__range_bins, "range_bins")
        process.serialize_floating(self.__carrier_frequency, "carrier_frequency")

    @classmethod
    @override
    def Deserialize(cls: Type[RadarCube], process: DeserializationProcess) -> RadarCube:
        azimuth_bins = process.deserialize_array("azimuth_bins", np.float64).flatten()
        zenith_bins = process.deserialize_array("zenith_bins", np.float64).flatten()
        doppler_bins = process.deserialize_array("doppler_bins", np.float64).flatten()
        range_bins = process.deserialize_array("range_bins", np.float64).flatten()
        return cls(
            data=process.deserialize_array("data", np.float64).reshape(
                (azimuth_bins.size, zenith_bins.size, doppler_bins.size, range_bins.size)
            ),
            azimuth_bins=azimuth_bins,
            zenith_bins=zenith_bins,
            doppler_bins=doppler_bins,
            range_bins=range_bins,
            carrier_frequency=process.deserialize_floating("carrier_frequency", 0.0),
        )
