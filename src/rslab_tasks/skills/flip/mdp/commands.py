# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command generator for flip targets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from ..flip_env import FlipEnv


class FlipCommand(CommandTerm):
    """Trigger a flip about a configured body-frame axis after a sampled delay."""

    cfg: FlipCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: FlipCommandCfg, env: FlipEnv):
        """Initialize command buffers and episode metrics."""
        super().__init__(cfg, env)
        self._axes = torch.tensor(cfg.axes, device=self.device)
        # command: trigger, body-frame rotation axis x/y
        self.flip_command = torch.zeros(self.num_envs, 3, device=self.device)
        self.trigger_time = torch.zeros(self.num_envs, device=self.device)
        # metrics
        self.metrics["rotation_error"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        """Describe the command dimensions and target rotation."""
        msg = "FlipCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tTarget rotation: {self.cfg.target_angle} rad\n"
        return msg

    """
    Properties.
    """

    @property
    def command(self) -> torch.Tensor:
        """The trigger and body-frame rotation axis x/y. Shape is (num_envs, 3).

        The trigger becomes active at the sampled episode time and remains active until reset.
        """
        return self.flip_command

    @property
    def axis_b(self) -> torch.Tensor:
        """The unit rotation axis in the body frame. Shape is (num_envs, 3)."""
        return torch.cat((self.command[:, 1:], torch.zeros_like(self.command[:, :1])), dim=-1)

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        """Record the absolute rotation error for each environment."""
        self.metrics["rotation_error"] = torch.abs(self.cfg.target_angle - self._env.rotation_angle)

    def _resample_command(self, env_ids: Sequence[int] | slice):
        """Sample a trigger time and rotation axis for selected environments."""
        self.trigger_time[env_ids] = torch.empty_like(self.trigger_time[env_ids]).uniform_(*self.cfg.trigger_time_range)
        self.flip_command[env_ids, 0] = (self.trigger_time[env_ids] <= 0.0).float()
        self.flip_command[env_ids, 1:] = self._axes[
            torch.randint(len(self.cfg.axes), self.trigger_time[env_ids].shape, device=self.device)
        ]

    def _update_command(self):
        """Activate the command once the sampled episode time is reached."""
        elapsed = self._env.episode_length_buf * self._env.step_dt
        self.flip_command[:, 0] = (elapsed >= self.trigger_time).float()


@configclass
class FlipCommandCfg(CommandTermCfg):
    """Configuration for the flip command generator."""

    class_type: type[FlipCommand] = FlipCommand

    trigger_time_range: tuple[float, float] = (0.0, 0.0)
    """Range of trigger times measured from the episode start, in seconds."""

    axes: tuple[tuple[float, float], ...] = MISSING
    """Candidate unit rotation axes in the body XY plane, sampled with equal probability."""

    target_angle: float = MISSING
    """Positive target rotation about the configured axis, in radians."""
