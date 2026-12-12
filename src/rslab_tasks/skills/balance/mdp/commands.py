# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity commands for front- or rear-foot balance."""

from __future__ import annotations

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import CommandTerm
from isaaclab.utils import configclass


class BalanceCommand(UniformVelocityCommand):
    """Generate timed front- or rear-foot balance commands.

    Sampled velocity targets become active at the trigger and return to zero at release.
    The target pitch switches at the trigger and returns to zero at release,
    without a prescribed rise trajectory.
    """

    cfg: BalanceCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg, env):
        """Initialize command buffers and episode metrics."""
        super().__init__(cfg, env)
        # command
        self._command = torch.zeros(self.num_envs, 4, device=self.device)
        self.trigger_time = torch.zeros(self.num_envs, device=self.device)
        self.target_pitch = torch.zeros(self.num_envs, device=self.device)
        # Balance success is recorded by the environment, not the velocity command.
        self.metrics.pop("success_rate")
        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)

    """
    Properties.
    """

    @property
    def command(self):
        """Velocity targets and the requested support sign.

        Shape is (num_envs, 4): heading-frame vx/vy, world-Z yaw rate, and support sign. The sign is +1 for
        front support, -1 for rear support, and zero before trigger or after release.
        """
        return self._command

    @property
    def target_gravity(self):
        """Target unit gravity in the body frame. Shape is (num_envs, 3)."""
        zeros = torch.zeros_like(self.target_pitch)
        return torch.stack((torch.sin(self.target_pitch), zeros, -torch.cos(self.target_pitch)), dim=-1)

    @property
    def support_mask(self):
        """Selected support feet in FL, FR, RL, RR order. Shape is (4,)."""
        return torch.tensor([self.cfg.support_front] * 2 + [not self.cfg.support_front] * 2, device=self.device)

    @property
    def holding(self):
        """Whether full target pitch is requested before release. Shape is (num_envs,)."""
        return self.command[:, 3] != 0.0

    """
    Implementation specific functions.
    """

    def reset(self, env_ids=None):
        """Reset command metrics without replacing the environment's balance success rate."""
        return CommandTerm.reset(self, env_ids)

    def _resample_command(self, env_ids):
        """Sample velocities through the parent and reset the balance schedule."""
        super()._resample_command(env_ids)
        self.trigger_time[env_ids] = torch.empty_like(self.trigger_time[env_ids]).uniform_(*self.cfg.trigger_time_range)
        self._command[env_ids] = 0.0
        self.target_pitch[env_ids] = 0.0

    def _update_command(self):
        """Expose sampled velocities only during the two-foot command."""
        super()._update_command()
        elapsed = self._env.episode_length_buf * self._env.step_dt
        active = (elapsed >= self.trigger_time) & (elapsed < self.cfg.release_time)
        self._command[:, :3] = self.vel_command_b * active[:, None]
        sign = 1.0 if self.cfg.support_front else -1.0
        self._command[:, 3] = sign * active
        self.target_pitch.copy_(self.cfg.pitch * self._command[:, 3])

    def _update_metrics(self):
        """Measure velocity error in the heading frame and orientation error."""
        heading = math_utils.yaw_quat(self.robot.data.root_quat_w.torch)
        velocity = math_utils.quat_apply_inverse(heading, self.robot.data.root_lin_vel_w.torch)
        self.metrics["error_vel_xy"] = torch.linalg.vector_norm(self.command[:, :2] - velocity[:, :2], dim=-1)
        self.metrics["error_vel_yaw"] = torch.abs(self.command[:, 2] - self.robot.data.root_ang_vel_w.torch[:, 2])
        self.metrics["orientation_error"] = torch.linalg.vector_norm(
            self.robot.data.projected_gravity_b.torch - self.target_gravity, dim=-1
        )


@configclass
class BalanceCommandCfg(UniformVelocityCommandCfg):
    """Configuration for two-foot balance velocity commands."""

    class_type: type[BalanceCommand] = BalanceCommand
    heading_command: bool = False
    rel_standing_envs: float = 0.0
    cmd_kind: str = "command/balance"
    element_names: list[str] = ["lin_vel_x", "lin_vel_y", "ang_vel_z", "support_sign"]

    support_front: bool = True
    """Whether the front pair supports the robot; otherwise use the rear pair."""

    pitch: float = math.radians(70.0)
    """Target pitch magnitude in radians; its sign follows the selected support pair."""

    trigger_time_range: tuple[float, float] = (0.5, 1.0)
    """Trigger-time range from episode start, in seconds."""

    release_time: float = 7.0
    """Episode time at which the command requests four-foot standing, in seconds."""
