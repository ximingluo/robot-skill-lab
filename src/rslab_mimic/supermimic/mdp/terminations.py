# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Termination thresholds shared by physical and learned motion tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def motion_end(env: ManagerBasedRLEnv) -> torch.Tensor:
    command = env.command_manager.get_term("motion")
    return torch.isin(command.time_steps + 1, command.motion.motion_ends)


def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    command = env.command_manager.get_term("motion")
    return (command.anchor_pos_w[:, 2] - command.robot_anchor_pos_w[:, 2]).abs() > threshold


def bad_anchor_ori(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    command = env.command_manager.get_term("motion")
    target = 2 * command.anchor_quat_w[:, :2].square().sum(-1) - 1
    actual = 2 * command.robot_anchor_quat_w[:, :2].square().sum(-1) - 1
    return (target - actual).abs() > threshold
