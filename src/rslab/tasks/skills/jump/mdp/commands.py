# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-distance jump commands."""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


class JumpCommand(CommandTerm):
    """Sample a jump direction and lock the landing target at the trigger.

    The sampled displacement is expressed in the robot heading frame at trigger time.
    The resulting world-frame target stays fixed until the command is resampled.
    """

    cfg: JumpCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg, env):
        """Initialize command buffers and episode metrics."""
        super().__init__(cfg, env)
        # command
        self._command = torch.zeros(self.num_envs, 5, device=self.device)
        self.displacement = torch.zeros(self.num_envs, 2, device=self.device)
        self.target_pos_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.trigger_time = torch.zeros(self.num_envs, device=self.device)
        self.triggered = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # metrics
        self.metrics["landing_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["yaw_error"] = torch.zeros(self.num_envs, device=self.device)

    """
    Properties.
    """

    @property
    def command(self):
        """Trigger, heading-frame XY displacement, world target height, and yaw rotation.

        Shape is (num_envs, 5). All components remain zero before the trigger.
        """
        return self._command

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids):
        """Sample a direction and delay, then clear the previous trigger."""
        # jump direction
        directions = torch.tensor(self.cfg.directions, device=self.device)
        count = self.trigger_time[env_ids].shape
        self.displacement[env_ids] = (
            directions[torch.randint(len(directions), count, device=self.device)] * self.cfg.distance
        )
        # trigger state
        sampled_trigger_time = torch.empty(count, device=self.device).uniform_(*self.cfg.trigger_time_range)
        sampled_standing = torch.rand(count, device=self.device) < self.cfg.rel_standing_envs
        # An infinite trigger time disables both the jump command and delayed assistance.
        self.trigger_time[env_ids] = torch.where(sampled_standing, torch.inf, sampled_trigger_time)
        self.triggered[env_ids] = False
        # target position
        self.target_pos_w[env_ids] = self._env.scene["robot"].data.root_pos_w.torch[env_ids, :2]
        # command reset
        self._command[env_ids] = 0.0

    def _update_command(self):
        """Lock newly triggered landing targets and publish active commands."""
        # newly triggered environments
        due = self._env.episode_length_buf * self._env.step_dt >= self.trigger_time
        ids = (due & ~self.triggered).nonzero().flatten()

        # Lock the target using the heading at trigger time, not the reset heading.
        robot = self._env.scene["robot"]
        offset = torch.zeros(len(ids), 3, device=self.device)
        offset[:, :2] = self.displacement[ids]
        heading = math_utils.yaw_quat(robot.data.root_quat_w.torch[ids])
        self.target_pos_w[ids] = robot.data.root_pos_w.torch[ids, :2] + math_utils.quat_apply(heading, offset)[:, :2]

        # active command
        self.triggered |= due
        self._command[:, 0] = self.triggered.float()
        self._command[:, 1:3] = self.displacement * self.triggered[:, None]
        self._command[:, 3] = self.cfg.target_height * self.triggered
        self._command[:, 4] = self.cfg.target_yaw * self.triggered

    def _update_metrics(self):
        """Record first-landing position and yaw errors in meters and radians.

        Both metrics remain zero before landing.
        """
        self.metrics["landing_error"] = (
            torch.linalg.vector_norm(self.target_pos_w - self._env.landing_position, dim=-1) * self._env.has_landed
        )
        self.metrics["yaw_error"] = torch.abs(self._env.yaw_rotation - self._command[:, 4]) * self._env.has_landed


@configclass
class JumpCommandCfg(CommandTermCfg):
    """Configuration for fixed-distance jumps with a delayed trigger."""

    class_type: type[JumpCommand] = JumpCommand
    trigger_time_range: tuple[float, float] = (0.5, 1.0)
    """Trigger-time range from episode start, in seconds."""

    rel_standing_envs: float = 0.0
    """Probability of disabling the jump when commands are resampled, including at reset."""

    directions: tuple[tuple[float, float], ...] = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    """Candidate unit XY directions in the heading frame, sampled with equal probability."""

    distance: float = 0.8
    """Horizontal displacement from the trigger position, in meters."""

    target_height: float = 0.6
    """Target base height in world coordinates, in meters."""

    target_yaw: float = 0.0
    """Signed yaw rotation from takeoff to landing about world Z, in radians."""
