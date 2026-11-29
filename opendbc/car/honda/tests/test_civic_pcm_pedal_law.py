"""Pure tests for the Civic Experimental PCM pedal-like law (no car interface needed)."""
import math

from opendbc.car.honda import civic_pcm
from opendbc.car.honda.civic_pcm import PedalLaw, accel_ceiling, road_load_fraction

SPEED = 25.0  # m/s, inside the full-weight range


def fresh(accel):
  """A law whose acceleration filter starts at the measured value, as it does after the controller's inactive call."""
  law = PedalLaw()
  law.reset(accel)
  return law


def settle(law, request, accel, speed=SPEED, ticks=300, **kwargs):
  out = None
  for _ in range(ticks):
    out = law.update(request, accel, speed, True, **kwargs)
  return out


def test_road_load_is_the_interceptor_wind_brake_curve_at_factor_one():
  assert road_load_fraction(0.0) == 0.001
  assert road_load_fraction(2.3) == 0.002
  assert road_load_fraction(35.0) == 0.15
  assert road_load_fraction(60.0) == 0.15
  assert math.isclose(road_load_fraction(28.0) * 4.8, 0.568, abs_tol=0.005)
  assert all(road_load_fraction(v + 1.0) >= road_load_fraction(v) for v in range(60))
  assert road_load_fraction(float("nan")) == 0.0


def test_inactive_returns_no_authority_and_clears_state():
  law = PedalLaw()
  settle(law, 0.3, 0.1)
  assert law.gas > 0.0
  assert law.update(0.3, 0.1, SPEED, False) == (0.0, 0.0, 0.0, False)
  assert law.gas == 0.0 and not law.shedding and law.accel == 0.1


def test_nonfinite_input_fails_closed():
  law = PedalLaw()
  for bad in (float("nan"), float("inf")):
    assert law.update(bad, 0.0, SPEED, True) == (0.0, 0.0, 0.0, False)
    assert law.update(0.2, bad, SPEED, True) == (0.0, 0.0, 0.0, False)
    assert law.update(0.2, 0.0, bad, True) == (0.0, 0.0, 0.0, False)


def test_driving_holds_the_acceleration_mode_lead_and_scales_gas_with_the_request():
  law = fresh(0.3)
  lead, gas, weight, release = settle(law, 0.3, 0.3)
  assert lead == civic_pcm.ACCEL_MODE_LEAD and weight == 1.0 and not release
  assert math.isclose(gas, 198 * 0.3 / accel_ceiling(SPEED), rel_tol=0.02)
  low = settle(fresh(0.1), 0.1, 0.1)[1]
  assert low < gas / 2.5 and low < 0.25 * 198


def test_table_scales_gas_but_cannot_trigger_liftoff_during_requested_acceleration():
  law = fresh(1.2)
  lead, gas, _, _ = settle(law, 1.4, 1.2, speed=15.)
  assert accel_ceiling(15.) < 1.2 and gas == 198 and lead == civic_pcm.ACCEL_MODE_LEAD
  # Neither a persistent shortfall nor waiting longer adds an integral to the command.
  for n in (5, 3000):
    assert math.isclose(settle(law, .2, 0., ticks=n)[1], 198 * .2 / accel_ceiling(SPEED))


def test_liftoff_starts_at_the_edge_of_the_acceleration_band_and_ignores_small_errors():
  law = fresh(.3)
  opts = dict(transmission_kph=SPEED * 3.6 * .981)
  frame = opts['transmission_kph'] * 1.041 / 3.6 - SPEED  # the PCM's own speed above vEgo
  assert settle(law, .2, .3, **opts)[0] == civic_pcm.ACCEL_MODE_LEAD
  # The PCM ignores the target above its acceleration-mode line: no ramp is spent there.
  lead = law.update(.05, .35, SPEED, True, **opts)[0]
  assert math.isclose(lead, frame + civic_pcm.HOLD_BAND_EDGE - civic_pcm.LEAD_RATE * .01)
  for _ in range(60):  # Sample at the wire rate.
    new_lead = settle(law, .05, .35, ticks=10, **opts)[0]
    assert 0 <= lead - new_lead <= .2 / 3.6 + 1e-9
    lead = new_lead
  assert math.isclose(lead, frame - 1. / 3.6)
  # The return to drive is not ramped.
  assert law.update(.4, .1, SPEED, True, **opts)[0] == civic_pcm.ACCEL_MODE_LEAD


def test_liftoff_without_the_pcm_frame_ramps_from_the_drive_lead_and_stays_at_or_above_speed():
  law = fresh(.3)
  settle(law, .2, .3)
  lead = law.update(-.2, .3, SPEED, True, transmission_kph=float('nan'))[0]
  assert math.isclose(lead, civic_pcm.ACCEL_MODE_LEAD - civic_pcm.LEAD_RATE * .01)
  assert settle(law, -.2, 0., ticks=700, transmission_kph=float('nan'))[0] == 0.


def test_material_slowdown_reaches_the_liftoff_target_at_once():
  law = fresh(.3)
  opts = dict(transmission_kph=SPEED * 3.6 * .981)
  frame = opts['transmission_kph'] * 1.041 / 3.6 - SPEED
  settle(law, .2, .3, **opts)
  assert math.isclose(law.update(civic_pcm.SOFT_REQUEST, .3, SPEED, True, **opts)[0], frame - 1. / 3.6)


def test_free_cruise_cap_is_not_a_veto_on_following_or_a_planner_slowdown():
  opts = dict(transmission_kph=SPEED * 3.6 * .981, pcm_set=SPEED + .4)
  for free, req, sheds in ((True, .05, False), (False, .05, True), (True, -.2, True)):
    law = fresh(.4)
    settle(law, req, .4, free_cruise=free, **opts)
    assert law.shedding == sheds


def test_free_cruise_cap_band_follows_the_high_reading_estimate():
  kph = SPEED * 3.6 * .981
  for over, at_cap in ((-2., False), (-1.4, True), (0., True), (2.9, True), (3.1, False)):
    law = fresh(.4)
    settle(law, .05, .4, free_cruise=True, transmission_kph=kph, pcm_set=kph * 1.041 / 3.6 - over / 3.6)
    assert law.shedding != at_cap
  # Without the PCM frame the estimate is wheel speed, which does not read high.
  for over, at_cap in ((1.4, True), (1.6, False)):
    law = fresh(.4)
    settle(law, .05, .4, free_cruise=True, transmission_kph=float('nan'), pcm_set=SPEED - over / 3.6)
    assert law.shedding != at_cap


def test_zero_crossing_never_starts_gas_or_holds_it_for_a_material_request():
  law = fresh(.1)
  assert law.update(-.01, .1, SPEED, True, free_cruise=True)[1] == 0
  previous = settle(law, .08, .1)[1]
  after = law.update(-.01, .1, SPEED, True, free_cruise=True, wire_gas=int(previous))[1]
  assert 0 < after < previous
  assert settle(law, -.01, .1, ticks=25, free_cruise=True, wire_gas=int(previous))[1] == 0
  for opts, req in ((dict(braking=True, free_cruise=True), -.01), ({}, -.01), (dict(free_cruise=True), -.10)):
    settle(law, .08, .1)
    assert law.update(req, .1, SPEED, True, **opts)[1] == 0
  assert law.update(-.5, 0., SPEED, True)[1:] == (0., 1., True)
  assert not law.update(-.49, 0., SPEED, True)[3]


def test_low_speed_blend_and_gap_reset():
  law = fresh(0.)
  assert [law.update(.2, 0., v, True)[2] for v in (6., 8., 10.)] == [0., .5, 1.]
  law.update(.4, 0., SPEED, True, tick=8)
  assert law.update(-.01, .4, SPEED, True, free_cruise=True, tick=25)[1] == 0.
  assert math.isclose(law.accel, .4)


def test_grade_only_counts_scale_in_above_two_mph_over_the_cruise_speed():
  f, mph = civic_pcm.grade_brake_counts, civic_pcm.MPH_TO_MS
  assert f(20, SPEED + 2 * mph, SPEED) == 0
  assert f(20, SPEED + 2.25 * mph, SPEED) in (9, 10)
  assert f(20, SPEED + 2.6 * mph, SPEED) == 20
  for cruise in (0., float('nan'), 255 / 3.6):
    assert f(20, SPEED, cruise) == 20
  assert f(20, 9.9, 9.) == 20  # below the pedal-like law's full-weight speed


def test_first_brake_command_waits_for_eight_counts_only_on_a_soft_request():
  f = civic_pcm.brake_onset_counts
  assert [f(c, 0, -.1, SPEED) for c in (0, 1, 7, 8, 40)] == [0, 0, 0, 8, 40]
  assert [f(c, 12, -.1, SPEED) for c in (1, 7)] == [1, 7]  # once on, unchanged down to zero
  assert f(1, 0, -.29, SPEED) == 0
  assert f(1, 0, civic_pcm.SOFT_REQUEST, SPEED) == 1  # a planner slowdown is never held back
  assert f(1, 0, -2., SPEED) == 1
  assert f(3, 0, 0., 9.9) == 3  # below the pedal-like law's full-weight speed
