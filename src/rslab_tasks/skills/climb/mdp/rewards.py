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
    """Reward synchronized wheel lift on each axle until first climb success.

    Positive progress is weighted by left-right synchronization, while negative
    progress is penalized in full. Division by the control interval compensates
    for time scaling in the reward manager.
    """
    # Group wheel progress by axle (FL, FR, RL, RR).
    wheel_progress = env.wheel_progress.reshape(-1, 2, 2)
    prev_wheel_progress = env.previous_wheel_progress.reshape_as(wheel_progress)
    # Compute progress and left-right synchronization for each axle.
    progress_delta = wheel_progress.mean(dim=-1) - prev_wheel_progress.mean(dim=-1)
    sync_factor = 1.0 - torch.abs(wheel_progress[..., 0] - wheel_progress[..., 1])
    # Apply synchronization weighting only to positive progress.
    reward = torch.clamp(progress_delta, min=0.0) * sync_factor + torch.clamp(progress_delta, max=0.0)
    return reward.mean(dim=-1) * env.before_success / env.step_dt


def climb_success(env):
    """Reward the first four-wheel support on the upper platform.

    Dividing by the control interval cancels reward-manager time scaling, so each successful
    episode receives exactly the configured weight once.
    """
    return env.first_success.float() / env.step_dt


def heading_l2(env):
    """Penalize world-frame heading error when summed wheel progress is between 0.2 and 3.8.

    The first success is latched until reset, so ``feet_progress`` ignores subsequent
    gains and losses. The heading penalty still uses live wheel progress to encourage
    alignment with world +X even when the robot drops into another pit.
    """
    progress = env.wheel_progress.sum(dim=-1)
    active = (progress > 0.2) & (progress < 3.8)
    yaw = math_utils.euler_xyz_from_quat(env.scene["robot"].data.root_quat_w.torch)[2]
    return math_utils.wrap_to_pi(yaw).square() * active


def assistance_cost(env):
    """Penalize an assistance impulse once on the next reward evaluation.

    Interval events run after rewards. The previous-step comparison charges their impulse
    on the following step, and division by the control interval preserves a fixed cost.
    """
    return (env.assistance_step == env.common_step_counter - 1).float() / env.step_dt