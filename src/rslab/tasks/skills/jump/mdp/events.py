# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity assistance events for jump skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def assist_jump(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    delay: float = 0.5,
    probability: float = 0.2,
    iteration: int = 500,
    strength: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Offer one delayed takeoff impulse toward the commanded world-frame base height.

    The required upward velocity is estimated from the remaining height using world -Z gravity.
    Only the velocity shortfall is corrected, scaled by ``strength``. No correction is applied at or
    above the target height. After the command delay, draw once per episode if takeoff has not
    occurred. Assistance is disabled after ``iteration`` PPO iterations of 24 steps.
    """
    # -- environment selection
    if env.common_step_counter >= iteration * 24:
        return
    command = env.command_manager.get_term("jump")
    due = env.episode_length_buf * env.step_dt >= command.trigger_time + delay
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = env_ids[due[env_ids] & ~env.assistance_attempted[env_ids]]
    env.assistance_attempted[ids] = True
    ids = ids[~env.has_taken_off[ids].bool()]
    ids = ids[torch.rand(ids.shape, device=env.device) < probability]
    if ids.numel() == 0:
        return
    env_ids = ids

    # -- assistance
    # extract the used quantities
    asset = env.scene[asset_cfg.name]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    # assist ascent using the remaining height
    height_error = command.cfg.target_height - asset.data.root_pos_w.torch[env_ids, 2]
    vertical_velocity = torch.sqrt(-2.0 * env.cfg.sim.gravity[2] * height_error.clamp_min(0.0))
    velocity[:, 2] += strength * (vertical_velocity - velocity[:, 2]).clamp_min(0.0) * (height_error > 0.0)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
    env.assistance_step[env_ids] = env.common_step_counter
