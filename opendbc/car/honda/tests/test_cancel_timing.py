import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, CruiseButtons
from opendbc.sunnypilot.car.tests.runtime_config import make_test_car_config

FRAME_NANOS = 10_000_000
SCM_BUTTONS = 0x296


class TestCancelTiming(unittest.TestCase):
  """openpilot and the SCM both send SCM_BUTTONS on the PT bus: ours must follow the SCM's, never run free."""

  def setUp(self):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC_BOSCH)
    CP_SP = CarInterface.get_non_essential_params_sp(CP, CAR.HONDA_CIVIC_BOSCH)
    self.CI = CarInterface(CP, CP_SP, make_test_car_config())
    self.CI.update([])  # messages are subscribed on first use
    self.dbc = DBC[CP.carFingerprint][Bus.pt]
    self.pt_bus = self.CI.CC.CAN.pt
    self.CC = structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(cancel=True)).as_reader()
    self.scm = CANPacker(self.dbc)

  def run_frames(self, n, scm_period=4, delay_nanos=0):
    """Returns (cycle, SCM counter, our frame) for every cancel sent."""
    sent, counter = [], None
    for i in range(n):
      now = (i + 1) * FRAME_NANOS
      msgs = []
      if scm_period and i % scm_period == 0:
        counter = (i // scm_period) % 4
        msgs.append(self.scm.make_can_msg("SCM_BUTTONS", self.pt_bus, {"COUNTER": counter}))
      self.CI.update([(now, msgs)])
      _, can_sends = self.CI.apply(self.CC, structs.CarControlSP(), now + delay_nanos)
      sent += [(i, counter, m) for m in can_sends if m[0] == SCM_BUTTONS]
    return sent

  def test_one_cancel_right_after_each_scm_frame(self):
    sent = self.run_frames(80)
    self.assertEqual([i for i, _, _ in sent], list(range(0, 80, 4)))
    self.assertTrue(all(m[2] == self.pt_bus for _, _, m in sent))

  def test_cancel_continues_the_scm_counter(self):
    parser = CANParser(self.dbc, [("SCM_BUTTONS", 0)], self.pt_bus)
    for i, scm_counter, m in self.run_frames(80):
      self.assertIn(SCM_BUTTONS, parser.update([(i, [m])]))  # checksum is valid
      self.assertEqual(parser.vl["SCM_BUTTONS"]["CRUISE_BUTTONS"], CruiseButtons.CANCEL)
      self.assertEqual(parser.vl["SCM_BUTTONS"]["COUNTER"], (scm_counter + 1) % 4)

  def test_no_cancel_when_late_or_without_scm(self):
    self.assertEqual(self.run_frames(40, delay_nanos=16_000_000), [])
    self.assertEqual(self.run_frames(40, scm_period=0), [])


if __name__ == "__main__":
  unittest.main()
