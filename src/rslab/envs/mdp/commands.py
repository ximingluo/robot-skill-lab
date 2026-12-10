# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity commands for interactive playback."""

from collections.abc import Sequence

from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg

from rslab.devices import gamepad, keyboard


class GamepadVelocityCommand(UniformVelocityCommand):
    """Broadcast commands from the most recently used gamepad or keyboard."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._gamepad = gamepad.Gamepad()
        self._use_keyboard = False
        self._pressed_keys = set()
        self._stick_reference = [0.0, 0.0, 0.0]
        self._velocity_ranges = (cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z)

    def _resample_command(self, env_ids: Sequence[int] | slice):
        # Isaac Lab also resamples on reset. Start at rest until the next input poll.
        self.vel_command_b[env_ids] = 0.0

    def _read_input(self) -> tuple[float, float, float]:
        """Return normalized forward, lateral and yaw inputs from the last active device.

        A newly pressed key takes priority over stick motion in the same step.
        Holding or releasing a key does not take control back from the gamepad.
        """
        sticks = self._gamepad.advance()
        keys = set()
        for visualizer in self._env.sim.visualizers:
            if hasattr(visualizer, "is_key_down"):
                keys = {key for key in "ikjluo" if visualizer.is_key_down(key)}
                break

        if keys - self._pressed_keys:
            self._use_keyboard = True
            self._stick_reference = list(sticks)
        elif self._use_keyboard:
            # Keep the closest-to-center reading since the key press, restarting at zero on reversal.
            # Measuring outward travel from there detects slow pushes while ignoring small stick jitter.
            for i, (value, ref) in enumerate(zip(sticks, self._stick_reference, strict=True)):
                if value * ref < 0:
                    self._stick_reference[i] = ref = 0.0
                if abs(value) - abs(ref) >= 0.05:
                    self._use_keyboard = False
                    break
                if abs(value) < abs(ref):
                    self._stick_reference[i] = value
        self._pressed_keys = keys
        return keyboard.velocity_input(keys) if self._use_keyboard else sticks

    def _update_command(self):
        # The parent applies heading and standing overrides here; the input device supplies the final command directly.
        axes = self._read_input()
        command = []
        for axis_value, (lower, upper) in zip(axes, self._velocity_ranges, strict=True):
            limit = lower if axis_value < 0.0 else upper
            command.append(abs(axis_value) * limit)
        self.vel_command_b[:] = self.vel_command_b.new_tensor(command)
