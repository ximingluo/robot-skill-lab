# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity assistance events for flip skills."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from ..flip_env import FlipEnv


def assist_flip(
    env: FlipEnv,
    env_ids: torch.Tensor,
    target_height: float,
    command_name: str,
    delay: float = 0.2,
    probability: float = 0.2,
    iteration: int = 500,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Offer one delayed assistance impulse per episode during the initial training iterations.

    After the trigger delay, sample once if the previous episode did not succeed. The training window
    uses 24 environment steps per PPO iteration. Target height is relative to the environment
    origin, in meters.
    """
    # -- environment selection
    # curriculum window
    if env.common_step_counter >= iteration * 24:
        return
    # command delay and per-episode eligibility
    command = env.command_manager.get_term(command_name)
    trigger_steps = torch.ceil(command.trigger_time[env_ids] / env.step_dt).long()
    delay_elapsed = env.episode_length_buf[env_ids] >= trigger_steps + math.ceil(delay / env.step_dt)
    eligible = delay_elapsed & ~env.assistance_attempted[env_ids]
    env_ids = env_ids[eligible]
    # consume the opportunity even when the previous episode succeeded or the draw fails
    env.assistance_attempted[env_ids] = True
    env_ids = env_ids[~env.previous_flip_succeeded[env_ids]]
    assist_mask = torch.rand(env_ids.shape, device=env.device) < probability
    env_ids = env_ids[assist_mask]
    if env_ids.numel() == 0:
        return

    # -- assistance
    # extract the used quantities
    asset = env.scene[asset_cfg.name]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    quat = asset.data.root_quat_w.torch[env_ids]
    axis_b = command.axis_b[env_ids]
    angle = (command.cfg.target_angle - env.rotation_angle)[env_ids]
    active = command.command[env_ids, 0]
    # assist ascent using the remaining height
    height_error = target_height + env.scene.env_origins[env_ids, 2] - asset.data.root_pos_w.torch[env_ids, 2]
    vertical_velocity = torch.sqrt(-2.0 * env.cfg.sim.gravity[2] * height_error.clamp_min(0.0))
    velocity[:, 2] += (
        (vertical_velocity - velocity[:, 2]).clamp_min(0.0) * (height_error > 0.0) * (angle > 0.0) * active
    )
    # assist rotation along the commanded body-frame axis
    angular_velocity = math_utils.quat_apply_inverse(quat, velocity[:, 3:])
    target_velocity = (5.0 * angle).clamp(0.0, 8.0)
    axial_velocity = torch.sum(angular_velocity * axis_b, dim=-1)
    correction = (target_velocity - axial_velocity).clamp_min(0.0) * (angle > 0.0) * active
    angular_velocity += correction.unsqueeze(-1) * axis_b
    velocity[:, 3:] = math_utils.quat_apply(quat, angular_velocity)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
    env.assistance_step[env_ids] = env.common_step_counter
