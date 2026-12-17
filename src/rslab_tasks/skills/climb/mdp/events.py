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
    env_ids: torch.Tensor | slice | None,
    iteration: int = 500,
    strength: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Help a slipping robot clear the pit edge and level its body before landing.

    A pit environment qualifies for a single draw per episode when the sum of its four
    wheel progress scores reaches at least 0.4 and then drops by at least 0.2 from its
    peak. A failed draw also consumes the attempt. The probability rises linearly from
    0.2 to 0.4 over the first half of the schedule, then follows a cosine decay to zero.

    Assistance changes the root velocity in two stages:

    * At launch, set the vertical speed for the larger of the base and rear-wheel
      clearance requirements. Aim 0.3 m beyond the forward edge at the trajectory
      apex without reducing the robot's existing forward speed.
    * On subsequent steps, start correcting pitch once the base reaches 0.6 m below
      its nominal standing height on the platform. Stop at a pitch of -0.05 rad or
      higher, after 0.8 s of correction, or on climb success. Pending corrections
      continue after the schedule stops accepting new launches.

    Args:
        env: Climb environment with per-episode wheel progress and assistance state.
        env_ids: Environments to update. A global interval event passes None for all environments.
        iteration: Schedule duration in PPO iterations of 24 control steps each.
            Nonpositive values disable new launches.
        strength: Multiplier for the target forward, vertical, and pitch velocities.
        asset_cfg: Robot whose root velocity is updated in the world frame.
    """
    # Each PPO iteration collects 24 environment steps.
    schedule_steps = iteration * 24
    if env.common_step_counter >= schedule_steps and not env.pending_rotation.any():
        return
    pits = env.pit_envs
    if env_ids is not None:
        pits = torch.zeros_like(env.pit_envs)
        pits[env_ids] = env.pit_envs[env_ids]

    asset = env.scene[asset_cfg.name]
    data = asset.data
    base_height = asset.cfg.init_state.pos[2]

    # -- angular velocity assistance
    # Finish ongoing corrections even after the launch schedule ends.
    succeeded = env.succeeded
    env.pending_rotation &= ~(pits & succeeded)
    # Once started, continue correcting pitch even if the base drops below the threshold.
    ready = data.root_pos_w.torch[:, 2] >= base_height - 0.6
    rotating = pits & env.pending_rotation & (ready | (env.turn_steps > 0))
    turn_ids = rotating.nonzero().flatten()
    if turn_ids.numel() > 0:
        gravity = data.projected_gravity_b.torch[turn_ids]
        pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
        env.turn_steps[turn_ids] += 1
        finished = (pitch >= -0.05) | (env.turn_steps[turn_ids] >= math.ceil(0.8 / env.step_dt))
        target_rate = (strength * 6.0 * (-pitch).clamp_min(0.0)).clamp_max(3.0)
        target_rate[finished] = 0.0

        # Project onto the body pitch axis in world coordinates to preserve roll and yaw rates.
        axis = torch.zeros_like(gravity)
        axis[:, 1] = 1.0
        axis = math_utils.quat_apply(data.root_quat_w.torch[turn_ids], axis)
        velocity = data.root_vel_w.torch[turn_ids]
        current_rate = (velocity[:, 3:] * axis).sum(dim=1)
        velocity[:, 3:] += (target_rate - current_rate)[:, None] * axis
        asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=turn_ids.int())
        env.pending_rotation[turn_ids[finished]] = False

    # -- assistance schedule
    if env.common_step_counter >= schedule_steps:
        return
    progress = env.common_step_counter / schedule_steps
    if progress <= 0.5:
        probability = 0.2 + 0.4 * progress
    else:
        probability = 0.2 * (1.0 + math.cos(math.pi * (2.0 * progress - 1.0)))

    # -- environment selection
    best = env.best_progress
    slipped = (best >= 0.4) & (best - env.wheel_progress.sum(dim=-1) >= 0.2)
    eligible = pits & slipped & ~succeeded & ~env.assistance_attempted
    candidates = eligible.nonzero().flatten()
    # Consume the attempt before sampling so a failed draw cannot be retried.
    env.assistance_attempted[candidates] = True
    launch_ids = candidates[torch.rand(candidates.shape, device=env.device) < probability]
    if launch_ids.numel() == 0:
        return

    # -- linear velocity assistance
    position = data.root_pos_w.torch[launch_ids]
    # The base may already clear the platform while the rear wheels are still in the pit.
    rear_z = env.feet_position[launch_ids, 2:, 2].amin(dim=1)
    height_gap = torch.maximum(base_height - position[:, 2], env.cfg.wheel_radius - rear_z).clamp_min(0.0)
    flight_time = (2.0 * height_gap / 9.81).sqrt().clamp_min(0.25)
    platform_width = env.scene.terrain.cfg.terrain_generator.sub_terrains["pits"].platform_width
    edge_x = env.scene.env_origins[launch_ids, 0] + platform_width / 2
    distance = (edge_x + 0.3 - position[:, 0]).clamp_min(0.0)

    # Preserve forward momentum when the robot is already fast enough to clear the edge.
    velocity = data.root_vel_w.torch[launch_ids]
    velocity[:, 0] = torch.maximum(velocity[:, 0], (strength * distance / flight_time).clamp_max(3.0))
    velocity[:, 2] = strength * (2.0 * 9.81 * height_gap).sqrt()
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=launch_ids.int())
    env.assistance_step[launch_ids] = env.common_step_counter
    env.pending_rotation[launch_ids] = True
