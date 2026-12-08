# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Minimal stationary balance rewards."""

import torch


def track_orientation_exp(env, std: float):
    """Track commanded projected gravity using an exponential kernel.

    The target switches between standing and balance with the command. Error is the squared
    Euclidean distance between the current and target unit gravity vectors.
    """
    target = env.command_manager.get_term("balance").target_gravity
    error = (env.scene["robot"].data.projected_gravity_b.torch - target).square().sum(dim=-1)
    return torch.exp(-error / std**2)


def track_base_height_exp(env, standing_height: float, biped_height: float, std: float):
    """Track the commanded base height using an exponential kernel.

    The target switches between standing and biped heights with the command. Heights and
    ``std`` are in meters, measured above the environment origin on flat ground.
    Actual foot contact does not gate the reward.
    """
    active = env.command_manager.get_command("balance")[:, 3] != 0.0
    target_height = torch.where(active, biped_height, standing_height)
    height = env.scene["robot"].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return torch.exp(-(height - target_height).square() / std**2)


def feet_contact(env):
    """Reward the complete commanded foot-contact pattern.

    Only the selected pair may touch during an active balance command. Otherwise,
    all four feet must touch.
    """
    command = env.command_manager.get_term("balance")
    target = torch.where(command.holding[:, None], command.support_mask, True)
    return (env.feet_contact == target).all(dim=1).float()


def balance_success(env):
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
