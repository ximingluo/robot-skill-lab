# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build MJCF scenes and control MuJoCo robots with Isaac Lab actuators."""

from collections.abc import Sequence
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from isaaclab.actuators import DCMotorCfg, DelayedPDActuatorCfg, IdealPDActuatorCfg
from isaaclab.utils import instantiate
from isaaclab.utils.string import resolve_matching_names, resolve_matching_names_values
from isaaclab.utils.types import ArticulationActions

from rslab.actuators.pace_actuator_cfg import PaceDCMotorCfg

#
# Model construction
#

SCENE_PATH = Path(__file__).resolve().parents[2] / "assets" / "scene.xml"
"""MJCF lighting, sky and terrain materials shared by replay scenes."""


def load_robot(path: str | Path, *, scene_path: str | Path = SCENE_PATH) -> mj.MjSpec:
    """Attach a robot to a bundled scene filename or an absolute MJCF path."""
    robot = mj.MjSpec.from_file(str(path))
    scene = mj.MjSpec.from_file(str(SCENE_PATH.parent / scene_path))
    scene.compiler.fusestatic = robot.compiler.fusestatic
    scene.attach(robot, frame=scene.worldbody.add_frame(), prefix="")
    return scene


def add_motors(spec: mj.MjSpec, names: Sequence[str]) -> None:
    """Add unit-gain, direct effort inputs for externally controlled scalar joints."""
    for name in names:
        spec.add_actuator(name=name, trntype=mj.mjtTrn.mjTRN_JOINT, target=name, gainprm=[1.0] + [0.0] * 9)


def joint_values(joint_names: list[str], values: float | dict[str, float], default: float = 0.0) -> np.ndarray:
    """Expand scalar or regex-keyed configuration values in the supplied joint order."""
    if not isinstance(values, dict):
        return np.full(len(joint_names), values, dtype=float)
    result = np.full(len(joint_names), default, dtype=float)
    joint_ids, _, matched = resolve_matching_names_values(values, joint_names)
    result[joint_ids] = matched
    return result


#
# Robot state and control
#


class Robot:
    """Expose MuJoCo state and hold joint targets between policy updates.

    Joint arrays follow the training order. Write targets in place using joint indices
    from find_joints, e.g. robot.joint_vel_target[wheel_ids] = wheel_speeds.
    """

    def __init__(self, model: mj.MjModel, cfg: dict, joint_names: Sequence[str], *, root: str) -> None:
        """Bind hinge and slide joints in training order to the saved robot configuration."""
        self.model = model
        self.data = mj.MjData(model)
        self.root_body_id = model.body(root).id
        self.joint_names = list(joint_names)

        # Joint, position and velocity indices differ when the model includes a free base.
        self.mj_joint_ids = np.array([model.joint(name).id for name in joint_names], dtype=int)
        self.qpos_ids = model.jnt_qposadr[self.mj_joint_ids]
        self.dof_ids = model.jnt_dofadr[self.mj_joint_ids]

        init_state = cfg["init_state"]
        self.default_joint_pos = joint_values(self.joint_names, init_state["joint_pos"])
        self.default_joint_vel = joint_values(self.joint_names, init_state["joint_vel"])

        self.joint_pos_target = self.default_joint_pos.copy()
        self.joint_vel_target = self.default_joint_vel.copy()
        self.joint_effort_target = np.zeros(len(joint_names))

        self.actuators = {}
        for name, params in cfg["actuators"].items():
            joint_ids = self.find_joints(params["joint_names_expr"])
            self.actuators[name] = _ActuatorGroup(self, joint_ids, params)

    @property
    def joint_pos(self) -> np.ndarray:
        """Joint positions [rad or m] in training order."""
        return self.data.qpos[self.qpos_ids]

    @property
    def joint_vel(self) -> np.ndarray:
        """Joint velocities [rad/s or m/s] in training order."""
        return self.data.qvel[self.dof_ids]

    @property
    def projected_gravity_b(self) -> np.ndarray:
        """World down direction expressed in the root frame."""
        return -self.data.xmat[self.root_body_id].reshape(3, 3)[2]

    @property
    def root_ang_vel_b(self) -> np.ndarray:
        """Root angular velocity in body axes [rad/s]."""
        return self._root_link_velocity_b()[:3]

    @property
    def root_link_lin_vel_b(self) -> np.ndarray:
        """Velocity of the root link origin in body axes [m/s]."""
        return self._root_link_velocity_b()[3:]

    @property
    def root_com_lin_vel_b(self) -> np.ndarray:
        """Velocity of the root center of mass in link axes [m/s]."""
        # Shift the reference point without rotating into MuJoCo's inertial axes.
        velocity = self._root_link_velocity_b()
        com_offset = self.model.body_ipos[self.root_body_id]
        return velocity[3:] + np.cross(velocity[:3], com_offset)

    @property
    def root_lin_vel_b(self) -> np.ndarray:
        """Isaac Lab shorthand for the root center of mass velocity [m/s]."""
        return self.root_com_lin_vel_b

    def find_joints(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> np.ndarray:
        """Return indices into the robot's joint arrays for Isaac Lab joint expressions."""
        indices, _ = resolve_matching_names(name_keys, self.joint_names, preserve_order=preserve_order)
        return np.asarray(indices)

    def reset(self) -> None:
        """Restore joints and held targets. The task sets the initial root pose."""
        self.data.qpos[self.qpos_ids] = self.default_joint_pos
        self.data.qvel[self.dof_ids] = self.default_joint_vel

        self.joint_pos_target[:] = self.default_joint_pos
        self.joint_vel_target[:] = self.default_joint_vel
        self.joint_effort_target.fill(0)

        for group in self.actuators.values():
            group.actuator.reset(None)

    @torch.no_grad()
    def compute_efforts(self) -> None:
        """Evaluate each explicit actuator against the current physics state."""
        for group in self.actuators.values():
            group.compute(self)

    def _root_link_velocity_b(self) -> np.ndarray:
        # XBODY uses the link origin. BODY uses the inertial frame at the center of mass.
        velocity = np.empty(6)
        mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_XBODY, self.root_body_id, velocity, 1)
        return velocity


#
# Actuators
#

# Snapshots identify the actuator implementation but omit its configuration type.
_ACTUATOR_CFGS = {
    "PaceDCMotor": PaceDCMotorCfg,
    "DCMotor": DCMotorCfg,
    "IdealPDActuator": IdealPDActuatorCfg,
    "DelayedPDActuator": DelayedPDActuatorCfg,
}


class _ActuatorGroup:
    """Map one training actuator group to MuJoCo motors."""

    def __init__(self, robot: Robot, joint_ids: np.ndarray, params: dict) -> None:
        """Bind a group of training joints to their same-named MuJoCo motors."""
        joint_names = [robot.joint_names[i] for i in joint_ids]
        self.joint_ids = joint_ids
        self.actuator_ids = np.array([robot.model.actuator(name).id for name in joint_names])

        if params.get("armature") is not None:
            robot.model.dof_armature[robot.dof_ids[joint_ids]] = joint_values(joint_names, params["armature"])

        actuator_params = params.copy()
        actuator_type = actuator_params.pop("class_type").split(":")[-1]
        actuator_cfg = _ACTUATOR_CFGS[actuator_type](**actuator_params)
        self.actuator = instantiate(actuator_cfg, joint_names, slice(None), num_envs=1, device="cpu")

    def compute(self, robot: Robot) -> None:
        """Write joint efforts for one physics step."""
        joint_ids = self.joint_ids
        control_action = ArticulationActions(
            joint_positions=_batch(robot.joint_pos_target[joint_ids]),
            joint_velocities=_batch(robot.joint_vel_target[joint_ids]),
            joint_efforts=_batch(robot.joint_effort_target[joint_ids]),
        )

        joint_pos = _batch(robot.joint_pos[joint_ids])
        joint_vel = _batch(robot.joint_vel[joint_ids])

        applied_action = self.actuator.compute(control_action, joint_pos, joint_vel)
        robot.data.ctrl[self.actuator_ids] = applied_action.joint_efforts[0].numpy()


def _batch(values: np.ndarray) -> torch.Tensor:
    """Isaac Lab expects float32 joint arrays with a leading environment dimension."""
    return torch.as_tensor(values, dtype=torch.float32).unsqueeze(0)
