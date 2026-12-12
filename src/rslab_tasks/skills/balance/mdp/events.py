# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity assistance events for balance skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def assist_balance(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    delay: float = 0.5,
    probability: float = 0.2,
    iteration: int = 500,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Assist rising using the potential-energy barrier above the support feet.

    Approximate the robot as a point mass at its whole-body center of mass, rotating about a
    fixed lateral axis through the commanded support feet. With support inertia ``m * r**2``,
    the minimum angular speed is ``sqrt(2 * g * height_gain / r**2)``. Only missing speed is
    added, together with the corresponding root linear velocity. Link rotational inertia,
    joint motion and contact losses are neglected; this is an estimate, not a balance controller.

    Draw once after the command delay and before release if balance has not been achieved.
    Assistance is disabled after ``iteration`` PPO iterations of 24 steps.
    """
    # -- environment selection
    if env.common_step_counter >= iteration * 24:
        return
    command = env.command_manager.get_term("balance")
    elapsed = env.episode_length_buf * env.step_dt
    due = (elapsed >= command.trigger_time + delay) & (elapsed < command.cfg.release_time)
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = env_ids[due[env_ids] & ~env.assistance_attempted[env_ids]]
    env.assistance_attempted[ids] = True
    ids = ids[~env.is_balanced[ids]]
    ids = ids[torch.rand(ids.shape, device=env.device) < probability]
    if ids.numel() == 0:
        return
    env_ids = ids
    target_pitch = command.cfg.pitch if command.cfg.support_front else -command.cfg.pitch

    # -- assistance
    # compute the support geometry
    asset = env.scene[asset_cfg.name]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    heading = math_utils.yaw_quat(asset.data.root_quat_w.torch[env_ids])
    foot_ids, _ = asset.find_bodies(env.cfg.feet_body_names, preserve_order=True)
    feet = asset.data.body_pos_w.torch[env_ids][:, foot_ids]
    pivot = feet[:, command.support_mask].mean(dim=1)
    masses = asset.data.body_mass.torch[env_ids]
    center_of_mass = (asset.data.body_com_pos_w.torch[env_ids] * masses[..., None]).sum(dim=1)
    center_of_mass /= masses.sum(dim=1, keepdim=True)
    offset = math_utils.quat_apply_inverse(heading, center_of_mass - pivot)
    radius_squared = offset[:, 0].square() + offset[:, 2].square()

    # estimate the required angular velocity
    gravity = asset.data.projected_gravity_b.torch[env_ids]
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    pitch_error = math_utils.wrap_to_pi(target_pitch - pitch)
    # Use the highest center-of-mass position along the rotation toward the target.
    target_height = -offset[:, 0] * pitch_error.sin() + offset[:, 2] * pitch_error.cos()
    peak_angle = torch.atan2(-offset[:, 0] * pitch_error.sign(), offset[:, 2])
    crosses_peak = (peak_angle >= 0.0) & (peak_angle <= pitch_error.abs())
    peak_height = torch.where(crosses_peak, radius_squared.sqrt(), target_height)
    height_gain = (peak_height - offset[:, 2]).clamp_min(0.0)
    gravity_magnitude = sum(component**2 for component in env.cfg.sim.gravity) ** 0.5
    required_speed = (2.0 * gravity_magnitude * height_gain / radius_squared.clamp_min(1.0e-6)).sqrt()

    # apply the velocity correction
    axis = torch.zeros_like(offset)
    axis[:, 1] = pitch_error.sign()
    axis = math_utils.quat_apply(heading, axis)
    current_speed = (velocity[:, 3:] * axis).sum(dim=1)
    speed_delta = (required_speed - current_speed).clamp_min(0.0)
    speed_delta *= (pitch_error.abs() > 0.2) & (height_gain > 0.0)
    angular_delta = axis * speed_delta[:, None]
    # A fixed-pivot rotation also changes root COM linear velocity by omega cross radius.
    root_offset = asset.data.root_com_pos_w.torch[env_ids] - pivot
    velocity[:, :3] += torch.linalg.cross(angular_delta, root_offset)
    velocity[:, 3:] += angular_delta
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
    env.assistance_step[env_ids[speed_delta > 0.0]] = env.common_step_counter
