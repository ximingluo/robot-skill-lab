# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for flip tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import flat_orientation_l2
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from ..flip_env import FlipEnv


def assistance_cost(env: FlipEnv) -> torch.Tensor:
    """Penalize each assistance impulse once, independently of the environment step size.

    The impulse is charged on the following step because interval events run after reward computation.
    Dividing by ``env.step_dt`` cancels reward-manager time scaling, so each impulse contributes
    exactly its configured weight.
    """
    # Interval events run after rewards; account for their impulse on the following step.
    return (env.assistance_step == env.common_step_counter - 1).float() / env.step_dt


def flip_success(
    env: FlipEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    angle_threshold: float,
) -> torch.Tensor:
    """Reward the first four-foot landing within the commanded rotation tolerance.

    Success requires the rotation error to be below ``angle_threshold`` and every selected foot's
    contact force magnitude to exceed 1 N. The success flag is retained until the episode resets.
    Dividing by ``env.step_dt`` makes the first success contribute exactly its configured weight.
    """
    sensor = env.scene[sensor_cfg.name]
    # rotation error
    target_angle = env.command_manager.get_term(command_name).cfg.target_angle
    angle_error = torch.abs(target_angle - env.rotation_angle)
    # foot contact
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids]
    land = (torch.linalg.vector_norm(forces, dim=-1) > 1.0).all(dim=1)
    # both rotation accuracy and foot contact.
    success = (angle_error < angle_threshold) & land

    # Detect newly successful environments before updating the episode-wide success flag.
    first_success = success & ~env.flip_succeeded
    env.flip_succeeded |= success
    return first_success.float() / env.step_dt


def rotation_progress(env: FlipEnv, command_name: str) -> torch.Tensor:
    """Reward progress toward the target rotation and penalize increasing overshoot.

    The reward is the change in a piecewise score: clipped rotation progress minus overshoot beyond
    ``target_angle + 0.5 * 3.14`` [rad]. Normalizing by the target angle and ``env.step_dt`` makes
    a complete rotation contribute one unit before weighting.
    """
    target_angle = env.command_manager.get_term(command_name).cfg.target_angle
    penalty_angle = target_angle + 0.5 * 3.14
    # rotation progress
    previous = env.previous_rotation_angle.clamp(0.0, target_angle)
    current = env.rotation_angle.clamp(0.0, target_angle)
    # Subtract excess from both scores so only changes beyond the margin affect the reward.
    previous -= (env.previous_rotation_angle - penalty_angle).clamp_min(0.0)
    current -= (env.rotation_angle - penalty_angle).clamp_min(0.0)
    # Cancel reward-manager time scaling and normalize one full rotation to one unit.
    return (current - previous) / (target_angle * env.step_dt)


def takeoff_height_exp(
    env: FlipEnv,
    target_height: float,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of the target takeoff height using an exponential kernel.

    Note:
        Height is measured relative to the environment origin. The reward is active only while the
        flip command is active during the first airborne phase. Any foot contact after takeoff
        latches ``env.has_landed`` until reset, preventing subsequent jumps from earning this reward.
    """
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_term(command_name)
    # height error
    height = asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    height_error = torch.square(height - target_height)
    # activation window
    active = (command.command[:, 0] > 0.0) & env.has_taken_off.bool() & ~env.has_landed
    return torch.exp(-height_error / std**2) * active


def ang_vel_orthogonal_l2(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize angular velocity perpendicular to the commanded flip axis using L2 squared kernel.

    This is computed by removing the axial component from the body-frame angular velocity.
    """
    asset = env.scene[asset_cfg.name]
    axis_b = env.command_manager.get_term(command_name).axis_b
    # axial projection
    angular_velocity = asset.data.root_ang_vel_b.torch
    axial_velocity = torch.sum(angular_velocity * axis_b, dim=-1, keepdim=True)
    # Remove rotation about the commanded axis; penalize only the perpendicular component.
    return torch.sum(torch.square(angular_velocity - axial_velocity * axis_b), dim=-1)


def landing_orientation_l2(
    env: FlipEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize non-flat base orientation after landing using L2 squared kernel.

    The penalty starts at the first foot contact after takeoff and remains active until reset.
    """
    return flat_orientation_l2(env, asset_cfg) * env.has_landed
