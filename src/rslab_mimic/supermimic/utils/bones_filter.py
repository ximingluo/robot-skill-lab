# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-ground eligibility of raw BONES-SEED G1 clips (SuperMimic Appendix E)."""

import csv
import math
import re
from pathlib import Path

import mujoco
import numpy as np

from rslab.assets import RSLAB_ASSETS_DIR

_G1_MODEL = RSLAB_ASSETS_DIR / "robots/g1/mjcf/g1.xml"

# Match action tokens so e.g. shadow_boxing and transition survive.
_ACTION = re.compile(
    r"(?:^|_)(?:stairs?|staircase|ladder|box|chair|sit|sitting|climb|climbing|wall|jump_off_\d+cm|"
    r"look_over_fence|crutches?|railing|vault|bench)(?:_|$)"
)
_SUPPORT = re.compile(
    r"\d+cm box|wall|chair|stairs|ladder|crutches?|bench|railing|horizontal bar|sunbed|edge|"
    r"(?:small|big) obstacle|small gap"
)


def support_clip_names(metadata: Path) -> set[str]:
    """Use the G1 filename including actor and mirror suffixes to match extracted CSVs too."""
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        return {
            Path(row["move_g1_path"]).stem
            for row in csv.DictReader(stream)
            if any(_SUPPORT.fullmatch(prop.strip()) for prop in re.split("[;,]", row["content_props"].lower()))
        }


def exclusion_reason(name: str, support_clips: set[str]) -> str | None:
    """Classify terrain and support dependencies before decoding the pose stream."""
    stem = Path(name).name
    if _ACTION.search(stem.lower()):
        return "name"
    if stem in support_clips:
        return "support_prop"
    return None


def _sustained(mask: np.ndarray, frames: int) -> bool:
    """Check consecutive frames within one clip."""
    boundaries = np.flatnonzero(~mask)
    return bool(np.any(np.diff(boundaries, prepend=-1, append=len(mask)) > frames))


class FeasibilityFilter:
    """Evaluate link heights and exact foot capsule clearances from MuJoCo FK."""

    def __init__(self, joints: list[str], fps: float):
        self.model = mujoco.MjModel.from_xml_path(str(_G1_MODEL))
        self.data = mujoco.MjData(self.model)
        # MuJoCo stores the free pelvis first, followed by the hinge angles in model order.
        self.joint_columns = [7 + joints.index(self.model.joint(i).name) for i in range(1, self.model.njnt)]
        self.fps = fps
        self.elevated_frames = math.ceil(0.6 * fps)
        self.floating_frames = math.ceil(0.5 * fps)
        self.feet = [self.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.endpoints = np.stack([self._foot_capsules(side) for side in ("left", "right")])

    def _foot_capsules(self, side: str) -> np.ndarray:
        # The lowest point of a capsule is the lower segment endpoint minus its radius.
        # Precompute both endpoints in each foot's local frame.
        points = []
        foot = self.model.body(f"{side}_ankle_roll_link")
        for index in range(int(foot.geomadr[0]), int(foot.geomadr[0] + foot.geomnum[0])):
            geom = self.model.geom(index)
            if geom.type[0] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                continue
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, geom.quat)
            axis = rotation.reshape(3, 3)[:, 2] * geom.size[1]
            for point in (geom.pos - axis, geom.pos + axis):
                points.append([*point, -geom.size[0]])
        return np.asarray(points)

    def _heights(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the lowest link origin and lowest foot surface at each frame."""
        heights = np.empty(len(qpos))
        foot_z_axes = np.empty((len(qpos), 2, 3))
        foot_heights = np.empty((len(qpos), 2))
        data = self.data
        for i, pose in enumerate(qpos):
            data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, data)
            heights[i] = data.xpos[1:, 2].min()  # Exclude the world body at z=0.
            for j, body in enumerate(self.feet):
                foot_z_axes[i, j] = data.xmat[body, 6:9]
                foot_heights[i, j] = data.xpos[body, 2]
        # Project foot-local endpoints onto world Z, then subtract each capsule radius.
        clearance = np.einsum("tfi,fki->tfk", foot_z_axes, self.endpoints[:, :, :3])
        clearance += foot_heights[:, :, None] + self.endpoints[:, :, 3]
        return heights, clearance.min(axis=(1, 2))

    def check(self, motion: np.ndarray) -> str | None:
        """Read root xyz, xyzw and joint angles in the source frame order."""
        pos = motion[:, :3]
        quat = motion[:, 3:7]
        qpos = np.column_stack((pos, quat[:, [3, 0, 1, 2]], motion[:, self.joint_columns]))
        heights, clearance = self._heights(qpos)
        if _sustained(heights > 0.20, self.elevated_frames):
            return "elevated_support"
        if heights.min() < -0.12 or np.mean(heights < -0.08) > 0.8:
            return "penetration"
        # The paper leaves the standing and stillness gates unspecified. Exclude ballistic jumps.
        upright = 1 - 2 * (quat[:, 0] ** 2 + quat[:, 1] ** 2) > 0.9
        speed = np.linalg.norm(np.gradient(pos, 1 / self.fps, axis=0), axis=1)
        standing = upright & (pos[:, 2] > 0.65) & (speed < 0.15)
        if _sustained(standing & (clearance > 0.02), self.floating_frames):
            return "floating_feet"
        return None
