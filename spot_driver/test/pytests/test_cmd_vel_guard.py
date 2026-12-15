"""
Unit tests for the cmd_vel guard that decides from polled robot state if cmd_vel should be dropped.
"""

# pylint: disable=no-member

from typing import List

import pytest
from bosdyn.api import robot_state_pb2

from spot_driver.cmd_vel_guard import SIT_INTENT_GRACE_S, SIT_TRANSITION_WINDOW_S, CmdVelGuard

BehaviorState = robot_state_pb2.BehaviorState
PowerState = robot_state_pb2.PowerState


class FakeClock:
    """Manually advanced clock."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make_state(behavior: int, motor_power: int = PowerState.STATE_ON) -> robot_state_pb2.RobotState:
    state = robot_state_pb2.RobotState()
    state.behavior_state.state = behavior
    state.power_state.motor_power_state = motor_power
    return state


@pytest.fixture(name="clock")
def clock_fixture() -> FakeClock:
    return FakeClock()


@pytest.fixture(name="guard")
def guard_fixture(clock: FakeClock) -> CmdVelGuard:
    return CmdVelGuard(stale_after_s=1.0, clock=clock)


def test_nothing_enabled_never_blocks(guard: CmdVelGuard) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_NOT_READY, PowerState.STATE_OFF))
    guard.note_sit_requested()
    decision = guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=False)
    assert not decision.blocked
    assert not decision.stale


def test_no_snapshot_is_stale_and_not_blocked(guard: CmdVelGuard) -> None:
    decision = guard.evaluate(skip_if_motor_power_off=True, skip_if_sitting=True)
    assert not decision.blocked
    assert decision.stale


def test_old_snapshot_is_stale(guard: CmdVelGuard, clock: FakeClock) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_NOT_READY))
    clock.now += 1.5
    decision = guard.evaluate(skip_if_motor_power_off=True, skip_if_sitting=True)
    assert not decision.blocked
    assert decision.stale


def test_none_state_is_ignored(guard: CmdVelGuard) -> None:
    guard.update_from_robot_state(None)
    assert guard.evaluate(skip_if_motor_power_off=True, skip_if_sitting=True).stale


@pytest.mark.parametrize(
    ("motor_power", "expected_blocked"),
    [
        (PowerState.STATE_ON, False),
        (PowerState.STATE_OFF, True),
        (PowerState.STATE_POWERING_ON, True),
        (PowerState.STATE_ERROR, True),
    ],
)
def test_motor_power_guard(guard: CmdVelGuard, motor_power: int, expected_blocked: bool) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_STANDING, motor_power))
    decision = guard.evaluate(skip_if_motor_power_off=True, skip_if_sitting=False)
    assert decision.blocked == expected_blocked


def test_motor_power_guard_disabled_ignores_power(guard: CmdVelGuard) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_STANDING, PowerState.STATE_OFF))
    assert not guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked


@pytest.mark.parametrize(
    ("behavior", "expected_blocked"),
    [
        (BehaviorState.STATE_NOT_READY, True),
        (BehaviorState.STATE_STANDING, False),
        (BehaviorState.STATE_STEPPING, False),
        (BehaviorState.STATE_TRANSITION, False),
        (BehaviorState.STATE_UNKNOWN, False),
    ],
)
def test_sitting_guard_by_polled_state(guard: CmdVelGuard, behavior: int, expected_blocked: bool) -> None:
    guard.update_from_robot_state(make_state(behavior))
    decision = guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True)
    assert decision.blocked == expected_blocked


def test_sitting_guard_disabled_ignores_state_and_intent(guard: CmdVelGuard) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_NOT_READY))
    guard.note_sit_requested()
    assert not guard.evaluate(skip_if_motor_power_off=True, skip_if_sitting=False).blocked


def test_sit_intent_blocks_before_poll_catches_up(guard: CmdVelGuard, clock: FakeClock) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_STANDING))
    guard.note_sit_requested()
    assert guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked
    clock.now += SIT_INTENT_GRACE_S + 0.1
    guard.update_from_robot_state(make_state(BehaviorState.STATE_STANDING))
    assert not guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked


def test_sit_intent_blocks_even_without_snapshot(guard: CmdVelGuard) -> None:
    guard.note_sit_requested()
    decision = guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True)
    assert decision.blocked
    assert not decision.stale


def test_transition_after_sit_request_is_blocked(guard: CmdVelGuard, clock: FakeClock) -> None:
    guard.note_sit_requested()
    clock.now += SIT_INTENT_GRACE_S + 0.1
    guard.update_from_robot_state(make_state(BehaviorState.STATE_TRANSITION))
    assert guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked
    clock.now += SIT_TRANSITION_WINDOW_S
    guard.update_from_robot_state(make_state(BehaviorState.STATE_TRANSITION))
    assert not guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked


def test_transition_without_sit_request_is_not_blocked(guard: CmdVelGuard) -> None:
    """A transition after a stand request, or one started elsewhere, must not block."""
    guard.update_from_robot_state(make_state(BehaviorState.STATE_TRANSITION))
    assert not guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked


def test_custom_grace_and_transition_window(clock: FakeClock) -> None:
    guard = CmdVelGuard(stale_after_s=100.0, sit_intent_grace_s=1.0, sit_transition_window_s=2.0, clock=clock)
    guard.update_from_robot_state(make_state(BehaviorState.STATE_TRANSITION))
    guard.note_sit_requested()
    clock.now += 0.9
    assert guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked  # inside grace
    clock.now += 0.2
    assert guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked  # grace over, in window
    clock.now += 1.0
    assert not guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked  # window over


def test_clear_sit_intent(guard: CmdVelGuard) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_STANDING))
    guard.note_sit_requested()
    guard.clear_sit_intent()
    assert not guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked


def test_external_stand_unblocks(guard: CmdVelGuard, clock: FakeClock) -> None:
    """Sitting is detected from the poll, and an external stand shows up in the next poll."""
    guard.update_from_robot_state(make_state(BehaviorState.STATE_NOT_READY))
    assert guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked
    clock.now += 0.2
    guard.update_from_robot_state(make_state(BehaviorState.STATE_STANDING))
    assert not guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).blocked


def test_power_reason_reported_before_sitting_reason(guard: CmdVelGuard) -> None:
    guard.update_from_robot_state(make_state(BehaviorState.STATE_NOT_READY, PowerState.STATE_OFF))
    reasons: List[str] = [
        guard.evaluate(skip_if_motor_power_off=True, skip_if_sitting=True).reason,
        guard.evaluate(skip_if_motor_power_off=False, skip_if_sitting=True).reason,
    ]
    assert "powered off" in reasons[0]
    assert "sitting" in reasons[1]
