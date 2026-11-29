"""Final 0x1fa/0x30c packets from the Experimental Civic controller, synthetic inputs only."""
import math

import pytest

from opendbc.car import structs
from opendbc.car.honda.tests.test_civic_pcm import control, interface
from opendbc.car.honda.tests.test_civic_pcm_speed_control import START, reference


def packets(reason=None, eligible=True, overspeed=0., speed=28.):
  ci, _ = interface(mvl=True, pedal_law=True, learning=True)
  cs = ci.CS.out
  cs.vEgo, cs.canValid = speed, True
  ci.CS.lowspeed_source = speed * 3.6 * .981
  cs.cruiseState.speed = speed
  brakes, propulsion = {}, {}
  for tick in range(90):
    now = START + 10_000_000 * tick
    cc, sp = control(.08), reference(speed, now)
    sp.civicPcmCoastEligible, sp.civicPcmCruiseSpeed = eligible, speed - overspeed
    cc.orientationNED = [0., math.asin(-1.05 / 9.81), 0.]
    if tick >= 40:
      if reason == 'lead':
        sp.leadOne.status = True
      elif reason == 'hud_lead':
        cc.hudControl.leadVisible = True
      elif reason == 'producer_veto':
        sp.civicPcmCoastEligible = False
      elif reason == 'stale':
        sp.civicPcmReferenceMonoTime = now - 500_000_000
      elif reason == 'invalid':
        cs.canValid = False
      elif reason == 'brake':
        cs.brakePressed = True
      elif reason == 'aeb':
        cs.stockAeb = True
      elif reason == 'stop':
        cc.actuators.longControlState = structs.CarControl.Actuators.LongControlState.stopping
      elif reason == 'slowdown':
        cc.actuators.accel = -.30
      elif reason == 'release':
        cc.actuators.accel = -.50
    _, outgoing = ci.apply(cc.as_reader(), sp, now)
    for addr, data, _ in outgoing:
      if addr == 0x1fa:
        brakes[tick] = (data[0] << 2) | (data[1] >> 6)
      elif addr == 0x30c:
        propulsion[tick] = (int.from_bytes(data[:2], 'big'), data[2])
  assert len(brakes) == 45 and len(propulsion) == 9
  return brakes, propulsion


def test_grade_only_brake_window_does_not_send_gas_instead():
  baseline, _ = packets(eligible=False)
  assert baseline[30] > 0
  for excess in (-.6, 0., .85, .894):
    brakes, prop = packets(overspeed=excess)
    assert not any(brakes.values())
    assert all(pair == (0, 0) for tick, pair in prop.items() if baseline[tick])
  middle, _ = packets(overspeed=1.02)
  assert 0 < middle[80] < baseline[80]
  assert packets(overspeed=1.2)[0] == baseline
  assert packets(speed=7.)[0] == packets(eligible=False, speed=7.)[0]


def test_wire_target_lifts_progressively_without_cutting_requested_mid_speed_acceleration():
  ci, _ = interface(mvl=True, pedal_law=True)
  cs = ci.CS.out
  cs.canValid, cs.vEgo, cs.aEgo, cs.cruiseState.speed = True, 15., 1.2, 30.
  ci.CS.lowspeed_source = cs.vEgo * .981 * 3.6
  wire = []
  for tick in range(500):
    req = 1.4 if tick < 200 else (.1 if tick < 490 else -.5)
    now = START + tick * 10_000_000
    cc = control(req)
    cc.orientationNED = [0., 0., 0.]
    _, frames = ci.apply(cc.as_reader(), reference(cs.vEgo, now), now)
    wire.extend((int.from_bytes(data[:2], 'big') * .01, data[2]) for addr, data, _ in frames if addr == 0x30c)
  assert len(wire) == 50
  assert all(abs(v - 64.) < .02 for v, _ in wire[:20])  # uncapped request; no mid-speed chops
  assert wire[19][1] == ci.CC.params.NIDEC_GAS_MAX
  assert 0 < wire[30][1] < wire[19][1]
  assert all(0 < prev[0] - cur[0] <= .22 for prev, cur in zip(wire[19:48], wire[20:49], strict=True))
  assert wire[-1] == (0., 0)


@pytest.mark.parametrize('reason', ['lead', 'hud_lead', 'producer_veto', 'stale', 'invalid', 'brake', 'aeb', 'stop', 'slowdown', 'release'])
def test_grade_allowance_drops_at_first_brake_packet_on_veto(reason):
  before, _ = packets(reason, eligible=False)
  after, prop = packets(reason)
  assert after[38] == 0 < before[38]
  assert after[40] == before[40] > 0
  assert prop[40] == (0, 0)
