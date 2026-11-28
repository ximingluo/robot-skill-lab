# SPDX-License-Identifier: Apache-2.0
#
# Modified from MimicKit (https://github.com/xbpeng/MimicKit).

import torch

from . import torch_util


def convert_to_local_body_pos(root_rot, body_pos):
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)
    local_body_pos = torch_util.quat_rotate(heading_inv_rot.unsqueeze(-2), body_pos)

    return local_body_pos


def convert_to_local_root_body_pos(root_rot, body_pos):
    root_inv_rot = torch_util.quat_conjugate(root_rot)
    local_body_pos = torch_util.quat_rotate(root_inv_rot.unsqueeze(-2), body_pos)

    return local_body_pos


def compute_char_obs(
    root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel, key_pos, global_obs, root_height_obs
):
    if global_obs:
        root_rot_obs = torch_util.quat_to_tan_norm(root_rot)
        root_vel_obs = root_vel
        root_ang_vel_obs = root_ang_vel
    else:
        heading_rot = torch_util.calc_heading_quat_inv(root_rot)
        local_root_rot = torch_util.quat_mul(heading_rot, root_rot)
        root_rot_obs = torch_util.quat_to_tan_norm(local_root_rot)
        root_vel_obs = torch_util.quat_rotate(heading_rot, root_vel)
        root_ang_vel_obs = torch_util.quat_rotate(heading_rot, root_ang_vel)

    joint_rot_obs = torch_util.quat_to_tan_norm(joint_rot).flatten(-2)

    obs = [root_rot_obs, root_vel_obs, root_ang_vel_obs, joint_rot_obs, dof_vel]

    if len(key_pos) > 0:
        root_pos_expand = root_pos.unsqueeze(-2)
        key_pos = key_pos - root_pos_expand
        if not global_obs:
            key_pos = convert_to_local_body_pos(root_rot, key_pos)

        key_pos_flat = torch.reshape(key_pos, [key_pos.shape[0], key_pos.shape[1] * key_pos.shape[2]])
        obs = obs + [key_pos_flat]

    if root_height_obs:
        root_h = root_pos[:, 2:3]
        obs = [root_h] + obs

    obs = torch.cat(obs, dim=-1)
    return obs


def convert_to_local(root_rot, root_vel, root_ang_vel, key_pos):
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)

    local_root_rot = torch_util.quat_mul(heading_inv_rot, root_rot)
    local_root_vel = torch_util.quat_rotate(heading_inv_rot, root_vel)
    local_root_ang_vel = torch_util.quat_rotate(heading_inv_rot, root_ang_vel)

    local_key_pos = torch_util.quat_rotate(heading_inv_rot.unsqueeze(-2), key_pos) if len(key_pos) > 0 else key_pos

    return local_root_rot, local_root_vel, local_root_ang_vel, local_key_pos
