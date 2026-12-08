# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Differentiable floating-base forward kinematics from native USD joint frames.

Adapted from HybridRobotics/mjlab_research forward_kinematics.py (Apache-2.0).
The per-component fused tensor pass and hinge-twist composition are retained.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

if TYPE_CHECKING:
    from pxr import Gf, Usd

Vec = tuple[torch.Tensor, ...]


class ForwardKinematics:
    """Tracked body poses and twists in the world frame, in explicit joint/body order."""

    def __init__(
        self,
        stage: Usd.Stage,
        robot_prim_path: str,
        joint_names: list[str],
        body_names: list[str],
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        """Read hinge topology from the spawned USD articulation once at startup.

        Joint frames supply the parent anchor, child anchor, and fixed rotation.
        The original fused tensor forward pass below is independent of the simulator.
        """
        from pxr import Usd, UsdPhysics

        def quaternion(value: Gf.Quatf | Gf.Quatd) -> torch.Tensor:
            quat = torch.tensor([*value.imaginary, value.real], dtype=torch.float64)
            return quat / quat.norm()

        self.joint_names = list(joint_names)
        self.body_names = list(body_names)
        self.joints = {}
        col_of = {name: col for col, name in enumerate(joint_names)}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim_path)):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            parent = joint.GetBody0Rel().GetTargets()[0].name
            child = joint.GetBody1Rel().GetTargets()[0].name
            q0, q1 = quaternion(joint.GetLocalRot0Attr().Get()), quaternion(joint.GetLocalRot1Attr().Get())
            rotation = quat_mul(q0, quat_conjugate(q1))
            anchor = torch.tensor(tuple(joint.GetLocalPos1Attr().Get()), dtype=torch.float64)
            parent_anchor = torch.tensor(tuple(joint.GetLocalPos0Attr().Get()), dtype=torch.float64)
            hinge = prim.IsA(UsdPhysics.RevoluteJoint)
            axis = torch.zeros(3, dtype=torch.float64)
            limits = (0.0, 0.0)
            if hinge:
                revolute = UsdPhysics.RevoluteJoint(prim)
                axis["XYZ".index(revolute.GetAxisAttr().Get())] = 1.0
                axis = quat_apply(q1, axis)
                limits = (
                    np.deg2rad(revolute.GetLowerLimitAttr().Get()),
                    np.deg2rad(revolute.GetUpperLimitAttr().Get()),
                )
            self.joints[child] = {
                "parent": parent,
                "rotation": rotation,
                "axis": axis,
                "column": col_of[prim.GetName()] if hinge else len(joint_names),
                "limits": limits,
                "hinge": hinge,
            }
            pure_axis = torch.cat([axis, torch.zeros(1)])
            turned = quat_mul(rotation, pure_axis)
            self.joints[child]["const"] = torch.cat(
                [
                    parent_anchor,
                    quat_apply(rotation, axis),
                    -anchor,
                    rotation[[3, 0, 1, 2]],
                    turned[[3, 0, 1, 2]],
                    torch.zeros(1),
                ]
            )

        # Front-pad root-to-body paths with identity steps, preserving the upstream kernel.
        identity = torch.zeros(18, dtype=torch.float64)
        identity[9] = 1.0
        constants, columns, paths = [identity], [len(joint_names)], []
        for body in body_names:
            path = []
            while body != body_names[0]:
                joint = self.joints[body]
                constants.append(joint["const"])
                columns.append(joint["column"])
                path.append(len(constants) - 1)
                body = joint["parent"]
            paths.append(list(reversed(path)))
        depth = max(map(len, paths))
        indices = torch.tensor([[0] * (depth - len(path)) + path for path in paths]).T
        self.consts = torch.stack(constants)[indices].to(device=device, dtype=dtype)
        self.col = torch.tensor(columns)[indices].to(device=device)

    def __call__(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        joint_pos: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Positions ``(..., R, 3)``, xyzw quaternions ``(..., R, 4)``, linear and
        angular velocities ``(..., R, 3)`` of the ``R`` bodies, in the world frame,
        from the root link's world pose and velocity and the joints ``(..., J)``."""
        joint_pos, joint_vel = (torch.nn.functional.pad(x, (0, 1)) for x in (joint_pos, joint_vel))
        zero, one = root_pos.new_zeros(()), root_pos.new_ones(())
        pos = lin = ang = (zero, zero, zero)
        quat = (one, zero, zero, zero)
        for col, consts in zip(self.col, self.consts, strict=True):
            c = consts.unbind(-1)
            half = (joint_pos[..., col] - c[17]) / 2
            # The hinge anchor and twist in the root frame, from the parent's pose.
            anchor = _add(pos, _rotate(quat, c[:3]))
            twist = tuple(a * joint_vel[..., col] for a in _rotate(quat, c[3:6]))
            turn = tuple(half.cos() * o + half.sin() * t for o, t in zip(c[9:13], c[13:17], strict=True))
            quat = _mul(quat, turn)
            pos = _add(anchor, _rotate(quat, c[6:9]))
            ang = _add(ang, twist)
            lin = _add(lin, _cross(anchor, twist))

        x, y, z, w = root_quat.unsqueeze(-2).unbind(-1)
        norm = (w * w + x * x + y * y + z * z).sqrt()
        root = (w / norm, x / norm, y / norm, z / norm)
        pos = _rotate(root, pos)
        ang = _add(root_ang_vel.unsqueeze(-2).unbind(-1), _rotate(root, ang))
        lin = _add(root_lin_vel.unsqueeze(-2).unbind(-1), _rotate(root, lin))
        lin = _add(lin, _cross(ang, pos))
        pos = _add(root_pos.unsqueeze(-2).unbind(-1), pos)
        state = torch.stack([*pos, *_mul(root, quat), *lin, *ang], dim=-1)
        pos_w, quat_w, lin_vel_w, ang_vel_w = state.split((3, 4, 3, 3), dim=-1)
        return pos_w, quat_w[..., [1, 2, 3, 0]], lin_vel_w, ang_vel_w


def _add(a: Vec, b: Vec) -> Vec:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rotate(q: Vec, v: Vec) -> Vec:
    """``v`` turned by the unit wxyz quaternion ``q``."""
    t = tuple(2 * x for x in _cross(q[1:], v))
    return _add(_add(v, tuple(q[0] * x for x in t)), _cross(q[1:], t))


def _mul(a: Vec, b: Vec) -> Vec:
    """The Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )
