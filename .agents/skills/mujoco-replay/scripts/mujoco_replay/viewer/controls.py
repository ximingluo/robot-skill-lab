# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GLFW input for native MuJoCo replay. Command ranges come from the task."""

from collections.abc import Sequence

import glfw
import numpy as np
from numpy.typing import ArrayLike

_FINE_SCALE = 0.3

_GAMEPAD_KEYS = {
    glfw.GAMEPAD_BUTTON_A: glfw.KEY_G,
    glfw.GAMEPAD_BUTTON_B: glfw.KEY_SPACE,
    glfw.GAMEPAD_BUTTON_X: glfw.KEY_X,
    glfw.GAMEPAD_BUTTON_Y: glfw.KEY_R,
    glfw.GAMEPAD_BUTTON_LEFT_BUMPER: glfw.KEY_Z,
    glfw.GAMEPAD_BUTTON_RIGHT_BUMPER: glfw.KEY_T,
    glfw.GAMEPAD_BUTTON_LEFT_THUMB: glfw.KEY_P,
    glfw.GAMEPAD_BUTTON_RIGHT_THUMB: glfw.KEY_F,
    glfw.GAMEPAD_BUTTON_DPAD_LEFT: glfw.KEY_V,
    glfw.GAMEPAD_BUTTON_DPAD_RIGHT: glfw.KEY_C,
    glfw.GAMEPAD_BUTTON_BACK: glfw.KEY_J,
    glfw.GAMEPAD_BUTTON_START: glfw.KEY_TAB,
}


class Controls:
    """Poll buttons and axes from the same controller, including while paused."""

    def __init__(self, ranges: ArrayLike | None = None, cruise_speed: float | None = None) -> None:
        """Configure body-frame velocity commands.

        Args:
            ranges: Lower and upper bounds for forward [m/s], lateral [m/s] and yaw
                [rad/s] commands, shape (3, 2). Each range spans zero. Omit to disable driving.
            cruise_speed: Forward speed [m/s] clipped to the configured range. Omit to disable cruise.
        """
        self.ranges = None if ranges is None else np.asarray(ranges, dtype=float)
        self.cruise_speed = cruise_speed

        self.gamepad_id: int | None = None
        self.previous_buttons: set[int] | None = None
        self.held_keys: set[int] = set()
        self.pending_events: set[int] = set()

        self.camera_pitch_input = 0.0
        self.command = np.zeros(3)
        self.command_source = "idle"
        self.wait_keyboard_release = False
        self.wait_gamepad_neutral = True

    def clear(self) -> None:
        """Cancel cruise and ignore held driving inputs until they return to neutral."""
        self.command.fill(0)
        self.command_source = "idle"
        self.wait_keyboard_release = self.wait_gamepad_neutral = True

    def key_callback(self, window: object, key: int, scancode: int, action: int, mods: int) -> None:
        """Record key transitions from the GLFW key callback."""
        if action == glfw.PRESS:
            self.held_keys.add(key)
            self.pending_events.add(key)
        elif action == glfw.RELEASE:
            self.held_keys.discard(key)

    def poll(self) -> set[int]:
        """Read the first available gamepad and return newly pressed GLFW keys."""
        if self.gamepad_id is None:
            for i in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1):
                if glfw.joystick_is_gamepad(i):
                    self.gamepad_id = i
                    self.previous_buttons = None
                    self.wait_gamepad_neutral = True
                    break

        state = glfw.get_gamepad_state(self.gamepad_id) if self.gamepad_id is not None else None
        return self.update(state)

    def update(self, state: tuple[Sequence[int], Sequence[float]] | None) -> set[int]:
        """Consume pending key presses and one GLFW gamepad snapshot."""
        events, self.pending_events = self.pending_events, set()
        self.camera_pitch_input = self._key_axis(glfw.KEY_UP, glfw.KEY_DOWN)
        axes = self._update_gamepad(state, events)

        if glfw.KEY_X in events:
            self.clear()
        elif self.ranges is not None:
            keyboard = self._keyboard_command()
            gamepad = self._gamepad_command(axes)
            self._update_command(keyboard, gamepad, glfw.KEY_G in events)
        return events

    #
    # Input devices
    #

    def _update_gamepad(
        self, state: tuple[Sequence[int], Sequence[float]] | None, events: set[int]
    ) -> Sequence[float] | None:
        if state is None:
            if self.gamepad_id is not None and self.command_source in ("pad", "auto"):
                self.clear()
            self.gamepad_id = None
            return None

        buttons, axes = state
        pressed = {key for button, key in _GAMEPAD_KEYS.items() if buttons[button]}
        # Use the first sample as a baseline so held buttons do not fire on connection.
        if self.previous_buttons is not None:
            events.update(pressed - self.previous_buttons)
        self.previous_buttons = pressed
        self.camera_pitch_input -= _deadzone(axes[glfw.GAMEPAD_AXIS_RIGHT_Y])
        return axes

    def _key_axis(self, positive: int, negative: int) -> int:
        return (positive in self.held_keys) - (negative in self.held_keys)

    def _keyboard_command(self) -> np.ndarray:
        command = np.array(
            [
                self._key_axis(glfw.KEY_W, glfw.KEY_S),
                self._key_axis(glfw.KEY_A, glfw.KEY_D),
                self._key_axis(glfw.KEY_Q, glfw.KEY_E),
            ],
            dtype=float,
        )
        if glfw.KEY_LEFT_CONTROL in self.held_keys or glfw.KEY_RIGHT_CONTROL in self.held_keys:
            command *= _FINE_SCALE
        return command

    @staticmethod
    def _gamepad_command(axes: Sequence[float] | None) -> np.ndarray:
        if axes is None:
            return np.zeros(3)

        command = np.array(
            [
                _deadzone(-axes[glfw.GAMEPAD_AXIS_LEFT_Y]),
                _deadzone(-axes[glfw.GAMEPAD_AXIS_LEFT_X]),
                _deadzone(-axes[glfw.GAMEPAD_AXIS_RIGHT_X]),
            ]
        )
        if axes[glfw.GAMEPAD_AXIS_LEFT_TRIGGER] > 0:
            command *= _FINE_SCALE
        elif axes[glfw.GAMEPAD_AXIS_RIGHT_TRIGGER] > 0 and command[:2].any():
            command[:2] /= np.abs(command[:2]).max()
        return command

    #
    # Velocity commands
    #

    def _update_command(self, keyboard: np.ndarray, gamepad: np.ndarray, toggle_cruise: bool) -> None:
        # After a reset, each device must return to neutral before it can drive again.
        if not keyboard.any():
            self.wait_keyboard_release = False
        if not gamepad.any():
            self.wait_gamepad_neutral = False

        if keyboard.any() and not self.wait_keyboard_release:
            self.command_source = "keyboard"
            command = keyboard
        elif gamepad.any() and not self.wait_gamepad_neutral:
            self.command_source = "pad"
            command = gamepad
        else:
            self._update_cruise(toggle_cruise)
            return

        # Forward and reverse speeds can have different limits.
        low, high = self.ranges.T
        self.command[:] = command * np.where(command < 0, -low, high)

    def _update_cruise(self, toggle: bool) -> None:
        if toggle and self.cruise_speed is not None:
            self.command_source = "idle" if self.command_source == "auto" else "auto"

        self.command.fill(0)
        if self.command_source == "auto":
            self.command[0] = np.clip(self.cruise_speed, *self.ranges[0])
        else:
            self.command_source = "idle"


def _deadzone(value: float) -> float:
    return np.copysign(max(abs(value) - 0.1, 0.0) / 0.9, value)
