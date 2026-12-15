"""Decides whether incoming cmd_vel messages should be dropped, based on polled robot state.

The guard keeps no ROS or Spot SDK client state. It is fed the robot state proto by the driver's periodic robot state
poll and answers `evaluate()` from the latest cached snapshot, so the cmd_vel callback never has to make an RPC.
"""

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from bosdyn.api import robot_state_pb2

# Default for how long after a sit request cmd_vel is dropped regardless of the polled state. Covers the lag between
# sending the sit command and the robot state poll noticing the posture change.
SIT_INTENT_GRACE_S = 3.0
# Default for how long after a sit request a TRANSITION behavior state is still interpreted as "sitting down" (the
# state is the same for sit->stand and stand->sit).
SIT_TRANSITION_WINDOW_S = 10.0


@dataclass(frozen=True)
class PostureSnapshot:
    """Immutable summary of the robot state fields the guard needs."""

    powered_on: bool
    behavior_state: int
    stamp: float


@dataclass(frozen=True)
class GuardDecision:
    """Result of evaluating the guard."""

    blocked: bool
    reason: str = ""
    stale: bool = False


class CmdVelGuard:
    """Thread safe cache of the latest posture snapshot plus the sit-intent timestamp."""

    def __init__(
        self,
        stale_after_s: float = 1.0,
        sit_intent_grace_s: float = SIT_INTENT_GRACE_S,
        sit_transition_window_s: float = SIT_TRANSITION_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """
        Args:
            stale_after_s: Age after which a robot state snapshot is considered stale.
            sit_intent_grace_s: How long after a sit request cmd_vel is dropped regardless of the polled state.
            sit_transition_window_s: How long after a sit request a TRANSITION state counts as sitting down.
            clock: Monotonic clock in seconds, injectable for tests.
        """
        self._stale_after_s = stale_after_s
        self._sit_intent_grace_s = sit_intent_grace_s
        self._sit_transition_window_s = sit_transition_window_s
        self._clock = clock
        self._lock = threading.Lock()
        self._snapshot: Optional[PostureSnapshot] = None
        self._sit_intent_stamp: Optional[float] = None

    def update_from_robot_state(self, robot_state: Optional[robot_state_pb2.RobotState]) -> None:
        """Store a new snapshot. Called from the robot state poll callback (any thread)."""
        if robot_state is None:
            return
        powered_on = robot_state.power_state.motor_power_state == robot_state_pb2.PowerState.STATE_ON
        snapshot = PostureSnapshot(
            powered_on=powered_on,
            behavior_state=robot_state.behavior_state.state,
            stamp=self._clock(),
        )
        with self._lock:
            self._snapshot = snapshot

    def note_sit_requested(self) -> None:
        """Record that a sit was requested through the driver."""
        with self._lock:
            self._sit_intent_stamp = self._clock()

    def clear_sit_intent(self) -> None:
        """Forget a previous sit request, for example when a stand is requested."""
        with self._lock:
            self._sit_intent_stamp = None

    def evaluate(self, skip_if_motor_power_off: bool, skip_if_sitting: bool) -> GuardDecision:
        """Return whether a cmd_vel message should be dropped.

        If the snapshot is missing or older than the staleness limit the decision is "not blocked" with `stale`
        set, so the caller can warn or fall back to something else.
        """
        if not (skip_if_motor_power_off or skip_if_sitting):
            return GuardDecision(blocked=False)

        now = self._clock()
        with self._lock:
            snapshot = self._snapshot
            intent_stamp = self._sit_intent_stamp
        intent_age = None if intent_stamp is None else now - intent_stamp

        if skip_if_sitting and intent_age is not None and intent_age < self._sit_intent_grace_s:
            return GuardDecision(blocked=True, reason="a sit was just requested")

        if snapshot is None or now - snapshot.stamp > self._stale_after_s:
            return GuardDecision(blocked=False, stale=True)

        if skip_if_motor_power_off and not snapshot.powered_on:
            return GuardDecision(blocked=True, reason="motors are powered off")

        if skip_if_sitting:
            behavior = snapshot.behavior_state
            if behavior == robot_state_pb2.BehaviorState.STATE_NOT_READY:
                return GuardDecision(blocked=True, reason="robot is sitting or not ready to move")
            if (
                behavior == robot_state_pb2.BehaviorState.STATE_TRANSITION
                and intent_age is not None
                and intent_age < self._sit_transition_window_s
            ):
                return GuardDecision(blocked=True, reason="robot is sitting down")

        return GuardDecision(blocked=False)
