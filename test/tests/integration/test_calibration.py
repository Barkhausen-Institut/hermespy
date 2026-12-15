# -*- coding: utf-8 -*-

from __future__ import annotations
from unittest import TestCase

import numpy as np
from scipy.constants import speed_of_light

from hermespy.channel import SpatialDelayChannel
from hermespy.core import AntennaMode, Transformation
from hermespy.simulation import SimulatedCustomArray, SimulatedIdealAntenna, StaticTrajectory
from hermespy.hardware_loop import PhysicalDeviceDummy, PhysicalScenarioDummy, ScalarAntennaCalibration

__author__ = "Jan Adler"
__copyright__ = "Copyright 2026, Barkhausen Institut gGmbH"
__credits__ = ["Jan Adler"]
__license__ = "AGPLv3"
__version__ = "1.6.0"
__maintainer__ = "Jan Adler"
__email__ = "jan.adler@barkhauseninstitut.org"
__status__ = "Prototype"


class TestScalarAntennaCalibration(TestCase):
    """Integration test of the scalar antenna calibration between two physical device dummies."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        self.carrier_frequency = 6e9
        self.bandwidth = 100e6
        self.oversampling_factor = 4
        self.wavelength = speed_of_light / self.carrier_frequency
        self.num_trials = 5

    def _random_array(self, num_tx: int, num_rx: int) -> SimulatedCustomArray:
        """Generate an antenna array with randomly placed elements and random phase weights.

        Args:
            num_tx: Number of transmitting antennas.
            num_rx: Number of receiving antennas.

        Returns: The randomized antenna array.
        """

        modes = [AntennaMode.TX] * num_tx + [AntennaMode.RX] * num_rx
        antennas = [
            SimulatedIdealAntenna(
                mode,
                Transformation.From_Translation(self.rng.uniform(-2, 2, 3) * self.wavelength),
                np.exp(2j * np.pi * self.rng.uniform()),
            )
            for mode in modes
        ]
        return SimulatedCustomArray(antennas)

    def _random_device(
        self, scenario: PhysicalScenarioDummy, position: np.ndarray, max_antennas: int
    ) -> PhysicalDeviceDummy:
        """Add a physical device dummy with a randomized antenna array at a given position to the scenario."""

        antennas = self._random_array(
            int(self.rng.integers(1, max_antennas + 1)), int(self.rng.integers(1, max_antennas + 1))
        )
        device = scenario.new_device(
            antennas=antennas,
            carrier_frequency=self.carrier_frequency,
            bandwidth=self.bandwidth,
            oversampling_factor=self.oversampling_factor,
            pose=StaticTrajectory(Transformation.From_Translation(position)),
        )
        device.pose = Transformation.From_Translation(position)
        return device

    def _assert_relative_phase(self, true_weights: np.ndarray, correction_weights: np.ndarray) -> None:
        """Assert that the correction weights compensate the true weights up to a common phase."""

        # A perfect correction results in a constant phase across all antenna ports
        compensated = true_weights * correction_weights
        compensated /= np.abs(compensated)
        np.testing.assert_allclose(compensated / compensated[0], np.ones_like(compensated), atol=1e-2)

    def test_estimate(self) -> None:
        """Scalar antenna calibration should compensate randomized antenna weights of the calibrated device"""

        for trial in range(self.num_trials):
            with self.subTest(trial=trial):
                # Place both devices at random positions with a guaranteed separation
                calibrated_position = self.rng.uniform(-5, 5, 3)
                direction = self.rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                reference_position = calibrated_position + self.rng.uniform(2, 10) * direction

                scenario = PhysicalScenarioDummy(42)
                calibrated_device = self._random_device(scenario, calibrated_position, 4)
                reference_device = self._random_device(scenario, reference_position, 2)

                scenario.set_channel(
                    calibrated_device,
                    reference_device,
                    SpatialDelayChannel(model_propagation_loss=False),
                )

                calibration = ScalarAntennaCalibration.Estimate(
                    scenario, calibrated_device, reference_device
                )

                # Validate dimensions
                self.assertEqual(
                    calibrated_device.antennas.num_transmit_antennas,
                    calibration.transmit_correction_weights.size,
                )
                self.assertEqual(
                    calibrated_device.antennas.num_receive_antennas,
                    calibration.receive_correction_weights.size,
                )

                # Validate the correction of the randomized antenna weights
                true_transmit_weights = np.array(
                    [a.weight for a in calibrated_device.antennas.transmit_antennas]
                )
                true_receive_weights = np.array(
                    [a.weight for a in calibrated_device.antennas.receive_antennas]
                )
                self._assert_relative_phase(
                    true_transmit_weights, calibration.transmit_correction_weights
                )
                self._assert_relative_phase(
                    true_receive_weights, calibration.receive_correction_weights
                )
