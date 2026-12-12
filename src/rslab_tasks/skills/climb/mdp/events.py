# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity assistance events for climb skills."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def assist_climb(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    iteration: int = 500,
    strength: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Assist a slipping pit climb once per episode by correcting root velocity.

    Eligible environments have lost progress after approaching the platform. The selection
    probability rises from 0.2 to 0.4, then decays to zero over ``iteration`` PPO iterations
    of 24 steps. Each environment receives at most one draw per episode.

    The target lies 0.3 m beyond the forward pit edge, at the nominal base height above
    the platform. Linear and pitch corrections use the original velocity assistance rule.
    """
    # -- selection
    progress = env.common_step_counter / (iteration * 24) if iteration > 0 else 1.0
    if progress >= 1.0:
        return
    probability = 0.2 + 0.4 * progress if progress <= 0.5 else 0.2 * (1.0 + math.cos(math.pi * (2.0 * progress - 1.0)))
    slipped = (env.best_progress >= 0.4) & (env.best_progress - env.wheel_progress.sum(dim=-1) >= 0.2)
    eligible = env.pit_envs & slipped & ~env.succeeded & ~env.assistance_attempted
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    env_ids = env_ids[eligible[env_ids]]
    env.assistance_attempted[env_ids] = True
    env_ids = env_ids[torch.rand(env_ids.shape, device=env.device) < probability]
    if env_ids.numel() == 0:
        return

    # -- assistance
    # extract the used quantities
    asset = env.scene[asset_cfg.name]
    target = asset.data.root_pos_w.torch[env_ids].clone()
    platform_width = env.scene.terrain.cfg.terrain_generator.sub_terrains["pits"].platform_width
    target[:, 0] = env.scene.env_origins[env_ids, 0] + platform_width / 2 + 0.3
    # Standard pit tiles have their upper surface at world Z = 0.
    target[:, 2] = asset.cfg.init_state.pos[2]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    # compute the assisted linear velocity
    position_error = target - asset.data.root_pos_w.torch[env_ids]
    velocity[:, :2] = (5.0 * strength * position_error[:, :2]).clamp(-3.0, 3.0)
    velocity[:, 2] = strength * torch.sqrt(2.0 * -env.cfg.sim.gravity[2] * position_error[:, 2].clamp_min(0.0))
    # compute the pitch error
    gravity = asset.data.projected_gravity_b.torch[env_ids]
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    quat = asset.data.root_quat_w.torch[env_ids]
    # transform angular velocity into the body frame
    angular_velocity = math_utils.quat_apply_inverse(quat, velocity[:, 3:])
    # set the assisted pitch velocity
    angular_velocity[:, 1] = (-6.0 * strength * pitch).clamp(-3.0, 3.0)
    # transform angular velocity into the world frame
    velocity[:, 3:] = math_utils.quat_apply(quat, angular_velocity)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
    env.assistance_step[env_ids] = env.common_step_counter
