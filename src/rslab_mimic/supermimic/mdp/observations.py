# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Physical state and actor observations in the world model's declared layouts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from ..models.representations import assemble_anchor_window, motion_anchor_window, motion_goal_window


def full_state(env: ManagerBasedRLEnv, representation: str) -> torch.Tensor:
    """Read link poses/twists, keeping simulator origins out of replay states."""
    robot = env.scene["robot"]
    data = robot.data
    if representation == "gencoord":
        return torch.cat(
            [
                data.root_link_pos_w.torch - env.scene.env_origins,
                data.root_link_quat_w.torch,
                data.joint_pos.torch,
                data.root_link_lin_vel_w.torch,
                data.root_link_ang_vel_w.torch,
                data.joint_vel.torch,
            ],
            dim=-1,
        )
    command = env.command_manager.get_term("motion")
    return torch.cat(
        [
            (command.robot_body_pos_w - env.scene.env_origins[:, None]).flatten(1),
            command.robot_body_quat_w.flatten(1),
            command.robot_body_lin_vel_w.flatten(1),
            command.robot_body_ang_vel_w.flatten(1),
        ],
        dim=-1,
    )


def joint_pos_rel(env: ManagerBasedRLEnv) -> torch.Tensor:
    data = env.scene["robot"].data
    return data.joint_pos.torch - data.default_joint_pos.torch + env.command_manager.get_term("motion").encoder_bias


def domain_params(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.command_manager.get_term("motion").domain_params


def motion_command_window(env: ManagerBasedRLEnv) -> torch.Tensor:
    command = env.command_manager.get_term("motion")
    return motion_goal_window(command.motion, command.time_steps)


def _motion_anchor_rel(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    command = env.command_manager.get_term("motion")
    target_pos, target_quat = motion_anchor_window(command.motion, command.time_steps)
    return assemble_anchor_window(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        target_pos + env.scene.env_origins[:, None],
        target_quat,
    )


def motion_anchor_pos_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _motion_anchor_rel(env)[0]


def motion_anchor_ori_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _motion_anchor_rel(env)[1]
