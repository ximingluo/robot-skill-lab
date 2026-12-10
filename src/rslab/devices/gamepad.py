# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GLFW gamepad input for planar locomotion."""

import logging
import time

import glfw

_LOGGER = logging.getLogger(__name__)


class Gamepad:
    """Read the first mapped GLFW controller.

    The caller must initialize GLFW before use and terminate it after playback.
    """

    def __init__(self):
        self._joystick_id = None
        self._next_scan_time = 0.0
        _LOGGER.info("[Gamepad] Waiting for a mapped controller.")

    @property
    def connected(self) -> bool:
        """Whether the last poll found a mapped controller."""
        return self._joystick_id is not None

    def advance(self) -> tuple[float, float, float]:
        """Return normalized forward, leftward and counterclockwise inputs in [-1, 1].

        All three inputs are zero while waiting for a controller or after disconnection.
        """
        glfw.poll_events()
        if self._joystick_id is None:
            now = time.monotonic()
            if now < self._next_scan_time:
                return (0.0, 0.0, 0.0)
            self._next_scan_time = now + 0.5
            for joystick_id in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1):
                if glfw.joystick_is_gamepad(joystick_id):
                    self._joystick_id = joystick_id
                    _LOGGER.info("[Gamepad] Connected: %s", glfw.get_gamepad_name(joystick_id))
                    break
            else:
                return (0.0, 0.0, 0.0)

        state = glfw.get_gamepad_state(self._joystick_id)
        if state is None:
            self._joystick_id = None
            _LOGGER.info("[Gamepad] Disconnected.")
            return (0.0, 0.0, 0.0)

        # GLFW axes point right and down. Body commands point forward, left and counterclockwise.
        axes = state.axes
        return (
            self._apply_dead_zone(-axes[glfw.GAMEPAD_AXIS_LEFT_Y]),
            self._apply_dead_zone(-axes[glfw.GAMEPAD_AXIS_LEFT_X]),
            self._apply_dead_zone(-axes[glfw.GAMEPAD_AXIS_RIGHT_X]),
        )

    @staticmethod
    def _apply_dead_zone(value: float) -> float:
        dead_zone = 0.1
        magnitude = max(abs(value) - dead_zone, 0.0) / (1.0 - dead_zone)
        return -magnitude if value < 0.0 else magnitude
