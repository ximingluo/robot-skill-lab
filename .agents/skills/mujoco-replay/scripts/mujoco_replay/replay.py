# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Control and physics clocks for a single MuJoCo task."""

from abc import ABC, abstractmethod

import mujoco as mj
import numpy as np
from numpy.typing import ArrayLike

from .policy import Observations, Policy
from .robot import Robot


class Replay(ABC):
    """Run policy updates at a fixed multiple of the physics timestep.

    Call reset after constructing the task. Subclasses define the initial scene,
    observation layout and interpretation of actions.
    """

    num_scenes: int = 1
    """Number of reset poses available in the same model."""

    def __init__(self, robot: Robot, policy: Policy, decimation: int) -> None:
        """Bind a policy to a robot for a fixed number of physics steps per action."""
        self.robot = robot
        self.model = robot.model
        self.data = robot.data
        self.policy = policy
        self.decimation = decimation

        self.actions = np.zeros(policy.num_actions, dtype=np.float32)
        self.scene = 0
        self.steps = 0

    def reset(self, scene: int = 0) -> None:
        """Reset the selected scene and prepare the first policy observation."""
        self.scene = scene
        self.steps = 0

        # -- reset policy history
        self.actions.fill(0)
        self.policy.reset()

        # -- initialize the robot and scene
        mj.mj_resetData(self.model, self.data)
        self.robot.reset()
        self.reset_scene(scene)

        # -- refresh derived quantities for the first observation
        mj.mj_forward(self.model, self.data)
        self._check_warnings()

    def step(self, command: ArrayLike = (0.0, 0.0, 0.0)) -> None:
        """Advance the simulation by one physics step."""
        # -- update the policy at the control frequency
        if self.steps % self.decimation == 0:
            # Integration leaves link poses one step behind. Reset already refreshed step zero.
            if self.steps:
                mj.mj_forward(self.model, self.data)

            observations = self.compute_observations(np.asarray(command, dtype=float))
            self.actions[:] = self.policy(observations)
            self.apply_actions(self.actions)

        # -- apply the held targets at the physics frequency
        self.robot.compute_efforts()
        mj.mj_step(self.model, self.data)
        self._check_warnings()
        self.steps += 1

    def is_done(self) -> bool:
        """Return whether the task has reached a terminal state after a physics step."""
        return False

    def reset_scene(self, scene: int) -> None:
        """Override to set the initial pose and clear task history before forward kinematics."""
        return None

    @abstractmethod
    def compute_observations(self, command: np.ndarray) -> Observations:
        """Build unbatched policy inputs. The actions buffer still holds the previous action."""

    @abstractmethod
    def apply_actions(self, actions: np.ndarray) -> None:
        """Convert one policy output to held joint targets."""

    def _check_warnings(self) -> None:
        # MuJoCo can reset unstable simulations and return a finite state.
        for warning in (
            mj.mjtWarning.mjWARN_BADQPOS,
            mj.mjtWarning.mjWARN_BADQVEL,
            mj.mjtWarning.mjWARN_BADQACC,
            mj.mjtWarning.mjWARN_BADCTRL,
        ):
            if self.data.warning[warning].number:
                raise FloatingPointError(f"{warning.name} at step {self.steps}.")
