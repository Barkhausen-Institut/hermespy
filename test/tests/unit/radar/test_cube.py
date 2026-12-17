# -*- coding: utf-8 -*-

from unittest import TestCase

import numpy as np
from numpy.testing import assert_array_almost_equal

from hermespy.radar import RadarCube
from ..utils import SimulationTestContext
from ..core.test_factory import test_roundtrip_serialization

__author__ = "Jan Adler"
__copyright__ = "Copyright 2026, Barkhausen Institut gGmbH"
__credits__ = ["Jan Adler"]
__license__ = "AGPLv3"
__version__ = "1.6.0"
__maintainer__ = "Jan Adler"
__email__ = "jan.adler@barkhauseninstitut.org"
__status__ = "Prototype"


class TestCube(TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.azimuth_bins = np.array([0.0, 1.0])
        self.zenith_bins = np.array([0.0, 0.5, 1.0])
        self.doppler_bins = np.array([0.0])
        self.range_bins = np.arange(10)
        self.carrier_frequency = 72e9

        self.data = rng.random((2, 3, 1, 10))

        self.cube = RadarCube(self.data, self.azimuth_bins, self.zenith_bins, self.doppler_bins, self.range_bins, self.carrier_frequency)

    def test_init(self) -> None:
        """Initialization arguments should be properly stored as class attributes"""

        assert_array_almost_equal(self.azimuth_bins, self.cube.azimuth_bins)
        assert_array_almost_equal(self.zenith_bins, self.cube.zenith_bins)
        assert_array_almost_equal(self.doppler_bins, self.cube.doppler_bins)
        assert_array_almost_equal(self.range_bins, self.cube.range_bins)
        self.assertEqual(self.carrier_frequency, self.cube.carrier_frequency)

    def test_angle_bin_inference(self) -> None:
        """Angle bins should be inferred from data if not provided"""

        cube = RadarCube(self.data[:1, :1, :, :], None, None, self.doppler_bins, self.range_bins)

        assert_array_almost_equal(np.zeros(1), cube.azimuth_bins)
        assert_array_almost_equal(np.zeros(1), cube.zenith_bins)

    def test_doppler_bin_inference(self) -> None:
        """Doppler bins should be inferred from data if not provided"""

        cube = RadarCube(self.data, self.azimuth_bins, self.zenith_bins, None, self.range_bins)

        assert_array_almost_equal(self.doppler_bins, cube.doppler_bins)

    def test_init_validation(self) -> None:
        """Radar cube initializations should raise ValueErrors on invalid arguments"""

        with self.assertRaises(ValueError):
            _ = RadarCube(np.zeros((4, 1, 10)), self.azimuth_bins, self.zenith_bins, self.doppler_bins, self.range_bins)

        with self.assertRaises(ValueError):
            _ = RadarCube(self.data, np.zeros(3), self.zenith_bins, self.doppler_bins, self.range_bins)

        with self.assertRaises(ValueError):
            _ = RadarCube(self.data, self.azimuth_bins, np.zeros(2), self.doppler_bins, self.range_bins)

        with self.assertRaises(ValueError):
            _ = RadarCube(self.data, self.azimuth_bins, self.zenith_bins, np.array([1, 2]), self.range_bins)

        with self.assertRaises(ValueError):
            _ = RadarCube(self.data, self.azimuth_bins, self.zenith_bins, self.doppler_bins, np.array([1, 2, 3]))

        with self.assertRaises(ValueError):
            _ = RadarCube(np.zeros((2, 1, 1, 10)), None, None, self.doppler_bins, self.range_bins)

        with self.assertRaises(ValueError):
            _ = RadarCube(np.zeros((1, 2, 1, 10)), None, None, self.doppler_bins, self.range_bins)

        with self.assertRaises(ValueError):
            _ = RadarCube(np.zeros((2, 3, 2, 10)), self.azimuth_bins, self.zenith_bins, None, self.range_bins)

        with self.assertRaises(ValueError):
            _ = RadarCube(self.data, self.azimuth_bins, self.zenith_bins, self.doppler_bins, self.range_bins, -1.0)

    def test_from_beams_grid(self) -> None:
        """Beams forming a complete grid should be sorted into azimuth and zenith dimensions"""

        azimuths, zeniths = np.array([-1.0, 0.0, 1.0]), np.array([0.1, 0.2])
        angles = np.stack(np.meshgrid(azimuths, zeniths, indexing="ij"), axis=-1).reshape((6, 2))
        expected_data = np.random.default_rng(1).random((3, 2, 4, 5))
        order = np.random.default_rng(2).permutation(6)

        cube = RadarCube.FromBeams(
            expected_data.reshape((6, 4, 5))[order], angles[order], np.arange(4), np.arange(5), 1e9
        )

        assert_array_almost_equal(expected_data, cube.data)
        assert_array_almost_equal(azimuths, cube.azimuth_bins)
        assert_array_almost_equal(zeniths, cube.zenith_bins)
        self.assertEqual(1e9, cube.carrier_frequency)

    def test_from_beams_scattered(self) -> None:
        """Directions not covered by any beam should be assigned zero power"""

        data = 1 + np.random.default_rng(1).random((3, 1, 5))
        cube = RadarCube.FromBeams(data, np.array([[1.0, 0.2], [0.0, 0.1], [1.0, 0.1]]))

        assert_array_almost_equal(np.array([0.0, 1.0]), cube.azimuth_bins)
        assert_array_almost_equal(np.array([0.1, 0.2]), cube.zenith_bins)
        assert_array_almost_equal(data[0], cube.data[1, 1])
        assert_array_almost_equal(data[1], cube.data[0, 0])
        assert_array_almost_equal(data[2], cube.data[1, 0])
        assert_array_almost_equal(np.zeros((1, 5)), cube.data[0, 1])

    def test_from_beams_validation(self) -> None:
        """Creating cubes from beams should raise ValueErrors on invalid arguments"""

        with self.assertRaises(ValueError):
            _ = RadarCube.FromBeams(np.zeros((1, 1, 1, 1)), np.zeros((1, 2)))

        with self.assertRaises(ValueError):
            _ = RadarCube.FromBeams(np.zeros((2, 1, 1)), np.zeros((1, 2)))

    def test_velocity_bins_validation(self) -> None:
        """Velocity bin comutation should raise RuntimeError if carrier frequency is unknown"""

        self.cube = RadarCube(self.data, self.azimuth_bins, self.zenith_bins, self.doppler_bins, self.range_bins, 0.0)
        with self.assertRaises(RuntimeError):
            _ = self.cube.velocity_bins

    def test_plot_range(self) -> None:
        """Range plots should be created properly"""

        with SimulationTestContext():
            _ = self.cube.plot_range(scale="lin")
            _ = self.cube.plot_range(scale="log")

    def test_plot_velocity(self) -> None:
        """Velocity plots should be created properly"""

        with SimulationTestContext():
            _ = self.cube.plot_velocity(scale="lin")
            _ = self.cube.plot_velocity(scale="log")


    def test_plot_range_angle(self) -> None:
        """Range-angle plots should be created properly"""

        with SimulationTestContext():
            _ = self.cube.plot_range_angle()

    def test_plot_range_velocity(self) -> None:
        """Range-velocity plots should be created properly"""

        with SimulationTestContext():
            _ = self.cube.plot_range_velocity()
            _ = self.cube.plot_range_velocity(scale="velocity")
            _ = self.cube.plot_range_velocity(scale="frequency")
            
    def test_plot_angles(self) -> None:
        """Angle plots should be created properly"""

        with SimulationTestContext():
            _ = self.cube.plot_angles()

    def test_normalize_power(self) -> None:
        """Power normalization should be performed properly"""

        self.cube.normalize_power()
        self.assertEqual(1, self.cube.data.max())

    def test_serialization(self) -> None:
        """Test radar cube serialization"""
        
        test_roundtrip_serialization(self, self.cube)
