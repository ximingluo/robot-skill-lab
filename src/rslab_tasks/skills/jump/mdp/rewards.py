# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Core rewards for one jump and its first landing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..jump_env import JumpEnv


def jump_height_exp(env: JumpEnv, std: float) -> torch.Tensor:
    """Track world-frame base height using an exponential kernel.

    The reward is active only between the first takeoff and the first subsequent foot contact.
    The target and ``std`` are expressed in meters; no flight duration is prescribed.
    """
    target = env.command_manager.get_term("jump").cfg.target_height
    error = env.scene["robot"].data.root_pos_w.torch[:, 2] - target
    return torch.exp(-error.square() / std**2) * env.has_taken_off * ~env.has_landed


def yaw_rotation_exp(env: JumpEnv, std: float) -> torch.Tensor:
    """Track commanded yaw rotation during the first flight using an exponential kernel.

    Rotation is measured about world Z relative to takeoff, in radians. The reward is
    active until the first subsequent foot contact; later bounces do not reactivate it.
    The target and ``std`` are in radians. A zero target rewards maintaining takeoff heading.
    """
    target = env.command_manager.get_command("jump")[:, 4]
    error = env.yaw_rotation - target
    return torch.exp(-error.square() / std**2) * env.has_taken_off * ~env.has_landed


def landing_position_exp(env: JumpEnv, std: float) -> torch.Tensor:
    """Track the first landing position using an exponential kernel.

    Landing accuracy is rewarded independently of the peak height reached during flight.
    After landing, the fixed score is paid every step until reset; later motion cannot improve it.
    The horizontal position error and ``std`` are expressed in meters.
    """
    command = env.command_manager.get_term("jump")
    error = (env.landing_position - command.target_pos_w).square().sum(dim=-1)
    return torch.exp(-error / std**2) * env.has_landed


def max_feet_contact_force(env: JumpEnv) -> torch.Tensor:
    """Return the largest current contact force magnitude across the feet."""
    return env.feet_contact_force.amax(dim=-1)


def jump_success(env):
    """Reward the first task success, independently of the environment step size.

    Success is evaluated and retained by the environment, even when this reward is disabled.
    Dividing by the control interval makes the first success contribute its configured weight.
    """
    return env.first_success.float() / env.step_dt


def assistance_cost(env):
    """Penalize each assistance impulse once, independently of the environment step size.

    Interval events run after rewards, so the impulse is charged on the following step.
    Dividing by the control interval makes each impulse contribute its configured weight.
    """
    return (env.assistance_step == env.common_step_counter - 1).float() / env.step_dt
