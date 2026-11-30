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
    target_height: float,
    strength: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Assist a jump toward a target base height relative to the environment origin, in meters.

    The required upward velocity is estimated from the remaining height using world -Z gravity.
    Only the velocity shortfall is corrected, scaled by ``strength``. No correction is applied at or
    above the target height. The task controls when to apply assistance during the jump.
    """
    # -- assistance
    # extract the used quantities
    asset = env.scene[asset_cfg.name]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    # assist ascent using the remaining height
    height_error = target_height + env.scene.env_origins[env_ids, 2] - asset.data.root_pos_w.torch[env_ids, 2]
    vertical_velocity = torch.sqrt(-2.0 * env.cfg.sim.gravity[2] * height_error.clamp_min(0.0))
    velocity[:, 2] += strength * (vertical_velocity - velocity[:, 2]).clamp_min(0.0) * (height_error > 0.0)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
