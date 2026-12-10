# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Reference motion loading and differentiable body-state lookup.

Source NPZ quaternions are wxyz; convert once on ingestion to Isaac Lab xyzw.
Adapted from HybridRobotics/mjlab_research tracking commands (Apache-2.0).
"""

import glob
import json
import os

import numpy as np
import torch

from .kinematics.forward_kinematics import ForwardKinematics

# Per-frame arrays of a motion file, which also holds ``joint_names`` and ``fps``.
MOTION_FIELDS = (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_pos",
    "joint_vel",
)


def resolve_motion_file(source: str | list[str]) -> list[str]:
    """The file paths of a motion source, with ``~`` expanded: a list's paths, an
    existing path as it is, or the sorted matches of a glob, which must have some."""
    if isinstance(source, list):
        return [os.path.expanduser(path) for path in source]
    source = os.path.expanduser(source)
    if not os.path.exists(source) and any(c in source for c in "*?[]"):
        files = sorted(glob.glob(source))
        return files
    return [source]


def load_clip(path: str) -> dict[str, np.ndarray]:
    """The arrays of the motion ``.npz`` file at ``path``."""
    keys = (*MOTION_FIELDS, "joint_names", "fps")
    with np.load(path) as data:
        return {key: data[key] for key in keys}


class MotionLoader:
    """Reference motion as per-frame tensors on ``device``: the root link's world pose
    and twist and the joint positions and velocities of all clips, concatenated.
    ``body_state`` computes the tracked bodies from them with ``fk``.

    ``motion_file`` is ``.npz`` files (one file, a list or a glob) or a directory
    written by ``scripts/supermimic/convert_motions.py``. ``motion_ends[i]`` is the exclusive end
    frame of clip ``i`` and ``motion_names[i]`` its name. The clips share ``fps``,
    have ``fk.joint_names`` as their joints and at least two frames each.
    """

    def __init__(self, motion_file: str | list[str], fk: ForwardKinematics, device: str = "cpu") -> None:
        files = resolve_motion_file(motion_file)
        if len(files) == 1 and os.path.isdir(files[0]):
            root = files[0]
            clips = []
            data = {key: np.load(os.path.join(root, f"{key}.npy")) for key in MOTION_FIELDS}
            motion_ends = np.load(os.path.join(root, "motion_ends.npy"))
            fps = float(np.load(os.path.join(root, "fps.npy")).item())
            with open(os.path.join(root, "joint_names.json")) as fh:
                clip_joints = [json.load(fh)]
            with open(os.path.join(root, "motion_names.json")) as fh:
                names = json.load(fh)
        else:
            clips = [load_clip(path) for path in files]
            motion_ends = np.cumsum([clip["joint_pos"].shape[0] for clip in clips])
            fps = float(clips[0]["fps"].item())
            clip_joints = [clip["joint_names"].tolist() for clip in clips]
            names = [os.path.splitext(os.path.basename(p))[0] for p in files]

        # Advanced indexing copies the full arrays, even when joint order is unchanged.
        if clips:
            for clip, joints in zip(clips, clip_joints, strict=True):
                if joints != fk.joint_names:
                    order = [joints.index(name) for name in fk.joint_names]
                    clip["joint_pos"] = clip["joint_pos"][:, order]
                    clip["joint_vel"] = clip["joint_vel"][:, order]
        elif clip_joints[0] != fk.joint_names:
            order = [clip_joints[0].index(name) for name in fk.joint_names]
            data["joint_pos"] = data["joint_pos"][:, order]
            data["joint_vel"] = data["joint_vel"][:, order]

        # Concatenate clips after putting their joints in native articulation order.
        if clips:
            data = {key: np.concatenate([clip[key] for clip in clips]) for key in MOTION_FIELDS}
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        self.root_pos_w = torch.tensor(data["root_pos_w"], dtype=torch.float32, device=device)
        self.root_quat_w = torch.tensor(data["root_quat_w"][:, [1, 2, 3, 0]], dtype=torch.float32, device=device)
        self.root_lin_vel_w = torch.tensor(data["root_lin_vel_w"], dtype=torch.float32, device=device)
        self.root_ang_vel_w = torch.tensor(data["root_ang_vel_w"], dtype=torch.float32, device=device)
        self.fk = fk
        self.fps = fps
        self.time_step_total = self.joint_pos.shape[0]
        self.motion_ends = torch.as_tensor(motion_ends, dtype=torch.long, device=device)
        self.motion_names: list[str] = names

    def body_state(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """World positions, xyzw quaternions, linear and angular velocities of the
        tracked bodies at ``frames``, without env origins."""
        return self.fk(
            self.root_pos_w[frames],
            self.root_quat_w[frames],
            self.joint_pos[frames],
            self.root_lin_vel_w[frames],
            self.root_ang_vel_w[frames],
            self.joint_vel[frames],
        )
