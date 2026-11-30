"""Test basic Beam."""

import pyant


class MockBeam(pyant.Beam):
    def gain(self):
        pass


def test_init():
    MockBeam().gain()
