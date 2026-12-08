# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Core rewards adapted from the M01 pit-climbing baseline."""

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg


def feet_progress(env):
    """Reward signed wheel-lift progress toward the platform.

    Positive and negative increments use the same scale. Dividing by the control interval
    cancels reward-manager time scaling, so the score measures progress rather than time
    spent at a height.
    """
    delta = env.progress - env.previous_progress
    return delta / env.step_dt


def climb_success(env):
    """Reward the first four-wheel support on the upper platform.

    Dividing by the control interval cancels reward-manager time scaling, so each successful
    episode receives exactly the configured weight once.
    """
    return env.first_success.float() / env.step_dt


def heading_l2(env):
    """Penalize world-heading error on pit tiles."""
    yaw = math_utils.euler_xyz_from_quat(env.scene["robot"].data.root_quat_w.torch)[2]
    return math_utils.wrap_to_pi(yaw).square() * env.pit_envs


def assistance_cost(env):
    """Penalize an assistance impulse once on the next reward evaluation.

    Interval events run after rewards. The previous-step comparison charges their impulse
    on the following step, and division by the control interval preserves a fixed cost.
    """
    return (env.assistance_step == env.common_step_counter - 1).float() / env.step_dt


def joint_pos_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """Penalize joint position deviations from the default pose based on the motion state.

    The penalty is scaled by ``stand_still_scale`` when both the command and planar body velocity are below
    their respective thresholds. It is also attenuated when the base is not upright.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    # compute the joint position penalty
    joint_pos_error = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    penalty = torch.linalg.norm(joint_pos_error, dim=1)
    # increase the penalty when the asset is standing still
    command_norm = torch.linalg.norm(command, dim=1)
    body_speed = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1)
    penalty = torch.where(
        torch.logical_or(command_norm > command_threshold, body_speed > velocity_threshold),
        penalty,
        stand_still_scale * penalty,
    )
    # scale the penalty by the uprightness of the base
    upright_scale = torch.clamp(-asset.data.projected_gravity_b.torch[:, 2], 0.0, 0.7) / 0.7
    return penalty * upright_scale
