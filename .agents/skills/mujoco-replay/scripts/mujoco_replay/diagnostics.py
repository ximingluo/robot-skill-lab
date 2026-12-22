# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint-space diagnostics independent of policy and rendering rates."""

import mujoco as mj
import numpy as np

from .robot import Robot


def contact_forces(model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """Sum world-frame contact forces [N] by rigid body, shape (nbody, 3)."""
    forces = np.zeros((model.nbody, 3))
    wrench = np.empty(6)
    for index, contact in enumerate(data.contact):
        if contact.efc_address < 0 or min(contact.geom) < 0:
            continue
        mj.mj_contactForce(model, data, index, wrench)
        # MuJoCo reports force on the second geom, with contact axes stored as rows.
        force = contact.frame.reshape(3, 3).T @ wrench[:3]
        body_a, body_b = model.geom_bodyid[contact.geom]
        forces[body_a] -= force
        forces[body_b] += force
    return forces


class JointMonitor:
    """Measure joint effort, position and velocity once per physics step.

    Measurements have shape (3, num_joints) in page order. Units for hinge and slide
    joints are N m and N, rad and m, and rad/s and m/s, respectively. The last axis
    of bounds stores lower and upper limits. Set velocity limits and dynamic bounds
    before sampling. Effort uses qfrc_actuator and excludes externally applied forces.

    The values array pairs integrated positions and velocities with the force from
    the preceding dynamics evaluation. The peak and excess arrays track absolute peaks
    and maximum violations. The first and seconds arrays record the first hit and
    cumulative time at or beyond either bound [s]. The any_seconds array counts
    each step once per page [s].
    """

    EFFORT, POSITION, VELOCITY = range(3)
    pages = ("Effort", "Position", "Velocity")

    def __init__(self, robot: Robot, joint_ids: np.ndarray | slice = slice(None)) -> None:
        """Monitor all training joints or a selection returned by robot.find_joints()."""
        self.robot = robot
        model = robot.model
        mj_joint_ids = robot.mj_joint_ids[joint_ids]
        self.names = np.asarray(robot.joint_names)[joint_ids].tolist()
        self.qpos_ids = robot.qpos_ids[joint_ids]
        self.dof_ids = robot.dof_ids[joint_ids]
        self.dt = model.opt.timestep

        # Actuator force limits may be upstream of gears or tendons. Only infer joint-side limits.
        self.bounds = np.tile([-np.inf, np.inf], (len(self.pages), len(mj_joint_ids), 1))
        for page, limited, ranges in (
            (self.EFFORT, model.jnt_actfrclimited, model.jnt_actfrcrange),
            (self.POSITION, model.jnt_limited, model.jnt_range),
        ):
            mask = limited[mj_joint_ids].astype(bool)
            self.bounds[page, mask] = ranges[mj_joint_ids[mask]]
        self.reset()

    def reset(self) -> None:
        """Clear measurements while retaining configured bounds."""
        self.elapsed = 0.0
        self.values = np.zeros(self.bounds.shape[:2])
        self.peak = np.zeros_like(self.values)
        self.excess = np.zeros_like(self.values)
        self.seconds = np.zeros_like(self.values)
        self.first = np.full_like(self.values, np.nan)
        self.any_seconds = np.zeros(len(self.pages))

    def sample(self) -> None:
        """Call once per physics step. Update bounds beforehand for time-varying joint limits."""
        data = self.robot.data
        self.values[self.EFFORT] = data.qfrc_actuator[self.dof_ids]
        self.values[self.POSITION] = data.qpos[self.qpos_ids]
        self.values[self.VELOCITY] = data.qvel[self.dof_ids]

        lower, upper = self.bounds[..., 0], self.bounds[..., 1]
        limit_error = np.maximum(lower - self.values, self.values - upper)
        at_limit = limit_error >= 0

        # -- record the first hit and cumulative time at each limit
        self.elapsed += self.dt
        self.first[at_limit & np.isnan(self.first)] = self.elapsed
        self.seconds += at_limit * self.dt
        self.any_seconds += at_limit.any(axis=1) * self.dt

        np.maximum(self.peak, np.abs(self.values), out=self.peak)
        np.maximum(self.excess, limit_error, out=self.excess)
