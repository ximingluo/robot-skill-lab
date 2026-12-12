# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# SPDX-License-Identifier: Apache-2.0
#
# Modified from MimicKit (https://github.com/xbpeng/MimicKit).

import math

import torch


def normalize_angle(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def normalize(x, eps: float = 1e-9):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(eps)


def quat_unit(a):
    return normalize(a)


def quat_conjugate(q):
    q_conj = q.clone()
    q_conj[..., :3].neg_()
    return q_conj


def quat_pos(x):
    q = torch.where(x[..., 3:] < 0, -x, x)
    return q


_QUAT_MUL_IDX = (3, 2, 1, 0, 2, 3, 0, 1, 1, 0, 3, 2, 0, 1, 2, 3)

_QUAT_MUL_SIGN = ((1.0, -1.0, 1.0, 1.0), (1.0, 1.0, -1.0, 1.0), (-1.0, 1.0, 1.0, 1.0), (-1.0, -1.0, -1.0, 1.0))

_QUAT_MUL_CONJ_SIGN = ((-1.0, 1.0, -1.0, 1.0), (-1.0, -1.0, 1.0, 1.0), (1.0, -1.0, -1.0, 1.0), (1.0, 1.0, 1.0, 1.0))


def quat_mul(a, b):
    return _quat_mul(a, b, _QUAT_MUL_SIGN)


def _quat_mul(a, b, sign_table):
    idx = torch.tensor(_QUAT_MUL_IDX, device=a.device, dtype=torch.long)
    sign = torch.tensor(sign_table, device=a.device, dtype=a.dtype)
    mat = a[..., idx].reshape(a.shape[:-1] + (4, 4)) * sign
    quat = (mat * b.unsqueeze(-2)).sum(dim=-1)
    return quat


def quat_rotate(q, v):
    q_v = q[..., :3]
    q_w = q[..., 3:]
    t = torch.linalg.cross(q_v, v)
    return torch.add(v, torch.addcmul(torch.linalg.cross(q_v, t), q_w, t), alpha=2.0)


def axis_or_default(mask, axis):
    # returns axis where mask is true and the default axis [0, 0, 1] elsewhere
    default_axis = torch.tensor((0.0, 0.0, 1.0), device=axis.device, dtype=axis.dtype)
    return torch.where(mask.unsqueeze(-1), axis, default_axis)


def axis_angle_to_quat(axis, angle):
    # axis is assumed to be unit length
    theta = (angle / 2).unsqueeze(-1)
    xyz = axis * theta.sin()
    w = theta.cos()
    return torch.cat([xyz, w], dim=-1)


def quat_to_exp_map(q):
    eps = 1e-5
    q = quat_pos(q)
    q_xyz = q[..., 0:3]
    length = torch.linalg.vector_norm(q_xyz, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(length, q[..., 3:4])
    exp_map = torch.where(length > eps, q_xyz * (angle / length), 0.0)
    return exp_map


def quat_to_tan_norm(q):
    ref_axes = torch.zeros((1,) * (q.dim() - 1) + (2, 3), device=q.device, dtype=q.dtype)
    ref_axes[..., 0, 0] = 1.0
    ref_axes[..., 1, 2] = 1.0
    norm_tan = quat_rotate(q.unsqueeze(-2), ref_axes)
    norm_tan = norm_tan.reshape(q.shape[:-1] + (6,))
    return norm_tan


def exp_map_to_axis_angle(exp_map):
    min_theta = 1e-5

    angle = torch.linalg.vector_norm(exp_map, dim=-1)
    axis = exp_map / angle.unsqueeze(-1)
    angle = normalize_angle(angle)

    mask = torch.abs(angle) > min_theta
    angle = torch.where(mask, angle, 0.0)
    axis = axis_or_default(mask, axis)

    return axis, angle


def exp_map_to_quat(exp_map):
    axis, angle = exp_map_to_axis_angle(exp_map)
    q = axis_angle_to_quat(axis, angle)
    return q


def quat_diff(q0, q1):
    # quat_mul(q1, quat_conjugate(q0))
    dq = _quat_mul(q1, q0, _QUAT_MUL_CONJ_SIGN)
    return dq


def quat_diff_angle(q0, q1):
    dq = quat_diff(q0, q1)
    length = torch.linalg.vector_norm(dq[..., 0:3], dim=-1)
    angle = 2.0 * torch.atan2(length, torch.abs(dq[..., 3]))
    return angle


def quat_normalize(q):
    q = quat_unit(quat_pos(q))  # normalized to positive and unit quaternion
    return q


def slerp(q0, q1, t):
    cos_half_theta = torch.sum(q0 * q1, dim=-1)

    neg_mask = cos_half_theta < 0
    q1 = torch.where(neg_mask.unsqueeze(-1), -q1, q1)

    cos_half_theta = torch.abs(cos_half_theta).unsqueeze(-1)
    t = t.unsqueeze(-1)

    # Both branches of torch.where are evaluated. Avoid division by zero for coincident rotations.
    small_angle = 1.0 - cos_half_theta.square() < 1e-6
    safe_cos = torch.where(small_angle, 0.0, cos_half_theta)
    half_theta = torch.acos(safe_cos)
    sin_half_theta = torch.sin(half_theta)

    ratio_a = torch.sin((1 - t) * half_theta) / sin_half_theta
    ratio_b = torch.sin(t * half_theta) / sin_half_theta

    spherical = ratio_a * q0 + ratio_b * q1
    linear = quat_unit((1 - t) * q0 + t * q1)

    return torch.where(small_angle, linear, spherical)


def calc_heading(q):
    yz = q[..., 1:3]
    xw = q[..., 0::3]
    rot_dir_x = 1 - 2 * (yz * yz).sum(dim=-1)
    rot_dir_y = 2 * (xw * yz).sum(dim=-1)

    heading = torch.atan2(rot_dir_y, rot_dir_x)
    return heading


def heading_to_quat(heading):
    theta = (heading / 2).unsqueeze(-1)
    zeros = torch.zeros_like(theta)
    heading_q = torch.cat([zeros, zeros, theta.sin(), theta.cos()], dim=-1)
    return heading_q


def calc_heading_quat_inv(q):
    heading = calc_heading(q)
    heading_q = heading_to_quat(-heading)
    return heading_q


_EULER_TO_QUAT_IDX = ((2, 3, 1), (5, 0, 7), (2, 0, 4), (5, 3, 1), (5, 0, 1), (2, 6, 4), (2, 0, 1), (5, 3, 4))


def euler_xyz_to_quat(roll, pitch, yaw):
    roll, pitch, yaw = torch.broadcast_tensors(roll, pitch, yaw)
    half_angles = torch.stack([roll, pitch, yaw], dim=-1) * 0.5
    sin = torch.sin(half_angles)
    cos_sin = torch.cat([torch.cos(half_angles), sin, -sin], dim=-1)

    idx = torch.tensor(_EULER_TO_QUAT_IDX, device=cos_sin.device, dtype=torch.long)
    terms = cos_sin[..., idx].prod(dim=-1).reshape(roll.shape + (4, 2))
    quat = terms.sum(dim=-1)
    return quat


def quat_twist_angle(q, twist_axis):
    q = quat_pos(q)
    twist_sin = torch.sum(q[..., 0:3] * twist_axis, dim=-1)
    twist_cos = q[..., 3]
    angle = 2.0 * torch.atan2(twist_sin, twist_cos)

    # like quat_to_axis_angle(), twists with sin(angle / 2) <= eps are set to zero
    eps = 1e-5
    is_small = torch.abs(angle) <= 2.0 * math.asin(eps)
    angle = torch.where(is_small, 0.0, angle)

    return angle


def sample_categorical(weights, n):
    # samples n indices with probability proportional to weights using the inverse cdf,
    # which unlike torch.multinomial also supports a symbolic n under torch.compile
    cdf = torch.cumsum(weights, dim=0)
    u = cdf[-1] * torch.rand([n], device=weights.device)
    idx = torch.searchsorted(cdf, u, right=True)
    idx = torch.clamp_max(idx, cdf.shape[0] - 1)
    return idx
