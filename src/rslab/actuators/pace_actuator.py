# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.actuators import DCMotor
from isaaclab.utils import DelayBuffer
from isaaclab.utils.types import ArticulationActions

if TYPE_CHECKING:
    # only for type checking
    from .pace_actuator_cfg import PaceDCMotorCfg


class PaceDCMotor(DCMotor):
    """Pace DC Motor actuator model with command delay.

    Position, velocity, and feed-forward effort targets are delayed by a configurable
    number of physics steps. The PD controller uses the current joint state.

    The software implementation is inspired by DelayedPDActuator.
    """

    cfg: PaceDCMotorCfg

    def __init__(self, cfg: PaceDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        self.positions_delay_buffer = DelayBuffer(cfg.max_delay_step, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay_step, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay_step, self._num_envs, device=self._device)
        self._delay_buffers = (self.positions_delay_buffer, self.velocities_delay_buffer, self.efforts_delay_buffer)
        self.update_time_lags(cfg.max_delay_step)

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        # Resample delays for the environments starting a new episode.
        self.update_time_lags(self.cfg.max_delay_step, env_ids)
        for delay_buffer in self._delay_buffers:
            delay_buffer.reset(env_ids)

    def update_time_lags(self, max_delay_step: int, env_ids: Sequence[int] | None = None):
        """Sample one delay per environment in [1, max_delay_step], or zero when disabled."""
        if env_ids is None:
            # Select all environments without allocating an index tensor.
            env_ids = slice(None)
        # Count selected environments for either slices or explicit indices.
        num_envs = len(range(self._num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        delays = torch.randint(
            low=min(1, max_delay_step),
            high=max_delay_step + 1,
            size=(num_envs,),
            device=self._device,
        )
        for delay_buffer in self._delay_buffers:
            delay_buffer.set_time_lag(delays, env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)
