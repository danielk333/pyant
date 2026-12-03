"""Test basic Beam."""

import pyant


class MockBeam(pyant.Beam):
    def gain(self):
        pass


def test_init():
    MockBeam().gain()


def test_copy_preserves_cassegrain_subclass_and_its_state():
    class CalibratedCassegrain(pyant.models.Cassegrain):
        def __init__(self, calibration):
            super().__init__(peak_gain=2)
            self.calibration = calibration

    beam = CalibratedCassegrain([1.0, 0.9])
    cloned = beam.copy()
    assert type(cloned) is CalibratedCassegrain
    assert cloned.peak_gain == beam.peak_gain
    assert cloned.calibration == beam.calibration
    cloned.calibration.append(0.8)
    assert beam.calibration == [1.0, 0.9]
