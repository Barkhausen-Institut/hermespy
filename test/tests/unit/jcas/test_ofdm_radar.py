# -*- coding: utf-8 -*-

from unittest import TestCase

import numpy as np
from scipy.constants import speed_of_light

from hermespy.radar.cube import CubeDimension
from hermespy.simulation import SimulatedDevice
from hermespy.jcas import OFDMRadar
from hermespy.modem import ElementType, GridElement, GridResource, OFDMWaveform, SymbolSection

__author__ = "Jan Adler"
__copyright__ = "Copyright 2026, Barkhausen Institut gGmbH"
__credits__ = ["Jan Adler"]
__license__ = "Jan Adler"
__version__ = "1.6.0"
__maintainer__ = "Jan Adler"
__email__ = "jan.adler@barkhauseninstitut.org"
__status__ = "Prototype"


class TestOFDMRadar(TestCase):
    """Test the OFDM radar."""

    def setUp(self) -> None:
        self.bandwidth = 20e6
        self.oversampling_factor = 2
        self.carrier_frequency = 2.4e9
        self.num_subcarriers = 1024

        self.device = SimulatedDevice(
            carrier_frequency=self.carrier_frequency,
            bandwidth=self.bandwidth,
            oversampling_factor=self.oversampling_factor,
        )
        self.radar = OFDMRadar(self.device)

        resources = [GridResource(64, prefix_ratio=.1, elements=[GridElement(ElementType.DATA, 15), GridElement(ElementType.REFERENCE, 1)])]
        structure = [SymbolSection(11, [0])]
        self.radar.waveform = OFDMWaveform(
            num_subcarriers=self.num_subcarriers,
            grid_resources=resources,
            grid_structure=structure,
        )

    def test_max_range(self) -> None:
        """Max range property should return the correct maximum range"""

        expected_max_range = speed_of_light / (2 * (self.bandwidth / self.num_subcarriers))
        self.assertAlmostEqual(expected_max_range, self.radar.max_range(self.bandwidth))

    def test_range_resolution(self) -> None:
        """Range resolution property should return the correct range resolution"""

        expected_range_resolution = self.radar.max_range(self.bandwidth) / self.radar.waveform.num_subcarriers
        self.assertAlmostEqual(expected_range_resolution, self.radar.range_resolution(self.bandwidth))

    def _symbol_duration(self) -> float:
        """Expected OFDM symbol duration including the cyclic prefix"""

        return (self.num_subcarriers + int(self.num_subcarriers * 0.1)) / self.bandwidth

    def test_doppler_properties(self) -> None:
        """Doppler resolution and maximum doppler should be derived from the symbol duration"""

        symbol_duration = self._symbol_duration()
        self.assertAlmostEqual(1 / (11 * symbol_duration), self.radar.relative_doppler_resolution(self.bandwidth))
        self.assertAlmostEqual(1 / (2 * symbol_duration), self.radar.max_relative_doppler(self.bandwidth))

    def test_doppler_axis(self) -> None:
        """Generated radar cubes should carry the correct doppler axis"""

        transmission = self.radar.transmit(self.device.state())
        reception = self.radar.receive(transmission.signal, self.device.state())

        expected_bins = 0.5 * np.fft.fftshift(np.fft.fftfreq(11, self._symbol_duration()))
        np.testing.assert_allclose(expected_bins, reception.cube.doppler_bins)
        np.testing.assert_allclose(expected_bins * speed_of_light / self.carrier_frequency, reception.cube.velocity_bins)

    def test_velocity_estimation(self) -> None:
        """A doppler-shifted echo should peak at the correct velocity bin"""

        resolution = self.radar.relative_doppler_resolution(self.bandwidth)
        for bin_offset in (-3, 0, 2):
            with self.subTest(bin_offset=bin_offset):
                doppler_shift = bin_offset * resolution
                expected_velocity = 0.5 * doppler_shift * speed_of_light / self.carrier_frequency

                transmission = self.radar.transmit(self.device.state())
                signal = transmission.signal.copy()
                sampling_rate = self.bandwidth * self.oversampling_factor
                signal *= np.exp(2j * np.pi * doppler_shift * np.arange(signal.shape[-1]) / sampling_rate)

                reception = self.radar.receive(signal, self.device.state())
                velocity_profile = np.sum(reception.cube.data, axis=(CubeDimension.AZIMUTH, CubeDimension.ZENITH, CubeDimension.RANGE), keepdims=False)
                estimated_velocity = reception.cube.velocity_bins[np.argmax(velocity_profile)]

                self.assertAlmostEqual(expected_velocity, estimated_velocity, places=6)

    def test_transmit_receive(self) -> None:
        """Transmitting and subsequently receiving should return in a correct radar estimate"""

        transmission = self.radar.transmit(self.device.state())
        reception = self.radar.receive(transmission.signal, self.device.state())

        # Range profile should peak at zero range
        range_profile = np.sum(reception.cube.data, axis=(CubeDimension.AZIMUTH, CubeDimension.ZENITH, CubeDimension.VELOCITY), keepdims=False)
        self.assertEqual(0, np.argmax(range_profile))

        # Velocity profile should peak at zero velocity
        velocity_profile = np.sum(reception.cube.data, axis=(CubeDimension.AZIMUTH, CubeDimension.ZENITH, CubeDimension.RANGE), keepdims=False)
        self.assertAlmostEqual(0.0, reception.cube.velocity_bins[np.argmax(velocity_profile)])

    def test_receive_validation(self) -> None:
        """Receive should raise RuntimeError if no cached transmission is available"""

        transmission = OFDMRadar(self.radar.waveform).transmit(self.device.state())
        with self.assertRaises(RuntimeError):
            _ = self.radar.receive(transmission.signal, self.device.state())
