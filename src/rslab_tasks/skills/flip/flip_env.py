# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based environment with per-episode flip progress."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv

if TYPE_CHECKING:
    from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn

    from .flip_env_cfg import FlipEnvCfg


class FlipEnv(ManagerBasedRLEnv):
    """Track rotation along the flip command axis, takeoff, and landing.

    History is captured before stepping. Read-only properties include the latest physics state,
    so rewards, terminations and observations see the same progress without advancing it.
    """

    cfg: FlipEnvCfg
    """Configuration for the environment."""

    def load_managers(self) -> None:
        """Initialize flip state before loading the environment managers.

        The scene is already available at this stage, so asset references and foot indices can
        be resolved. Progress, episode outcome, and assistance buffers must be initialized before
        the parent method creates the observation manager, which evaluates terms using this state.
        """
        # scene
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_forces"]
        self._feet_contact_ids, _ = self._contact_sensor.find_bodies(self.cfg.feet_body_names, preserve_order=True)
        # flip progress
        self.previous_rotation_angle = torch.zeros(self.num_envs, device=self.device)
        self._previous_root_quat_w = self._robot.data.root_quat_w.torch.clone()
        self._flip_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._has_taken_off = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._has_landed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # episode
        self._succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.previous_flip_succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # assistance
        self.assistance_attempted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.assistance_step = torch.full((self.num_envs,), -2, dtype=torch.long, device=self.device)
        super().load_managers()

    """
    Properties.
    """

    @property
    def rotation_angle(self) -> torch.Tensor:
        """Accumulated rotation along the commanded axis in radians. Shape is (num_envs,)."""
        delta_quat = math_utils.quat_mul(
            math_utils.quat_conjugate(self._previous_root_quat_w), self._robot.data.root_quat_w.torch
        )
        axis_b = self.command_manager.get_term("flip").axis_b
        rotation = torch.sum(math_utils.axis_angle_from_quat(delta_quat) * axis_b, dim=-1)
        return self.previous_rotation_angle + rotation * self._flip_active

    @property
    def feet_contact(self) -> torch.Tensor:
        """Foot contact flags in configured order. Shape is (num_envs, 4)."""
        forces = self._contact_sensor.data.net_forces_w.torch[:, self._feet_contact_ids]
        return torch.linalg.vector_norm(forces, dim=-1) > 1.0

    @property
    def first_success(self) -> torch.Tensor:
        """Return the first four-foot landing within the target rotation tolerance."""
        target = self.command_manager.get_term("flip").cfg.target_angle
        angle_error = torch.abs(target - self.rotation_angle)
        success = (angle_error < self.cfg.success_angle_threshold) & self.feet_contact.all(dim=1)
        return success & ~self._succeeded

    @property
    def succeeded(self) -> torch.Tensor:
        """Return whether the flip has succeeded during this episode, latched until reset."""
        return self._succeeded | self.first_success

    @property
    def has_taken_off(self) -> torch.Tensor:
        """Return a float flag for all feet losing contact during an active command, latched until reset."""
        airborne = ~self.feet_contact.any(dim=1)
        return (self._has_taken_off | (airborne & self._flip_active)).float()

    @property
    def has_landed(self) -> torch.Tensor:
        """Return a bool flag for any foot contact after takeoff, latched until reset."""
        return self._has_landed | (self._has_taken_off & self.feet_contact.any(dim=1))

    """
    Operations.
    """

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Advance one control step after storing the previous flip state."""
        # store history before physics; properties include the new state when managers evaluate their terms
        self._succeeded.copy_(self.succeeded)
        self.previous_rotation_angle.copy_(self.rotation_angle)
        self._has_taken_off.copy_(self.has_taken_off)
        self._has_landed.copy_(self.has_landed)
        self._previous_root_quat_w.copy_(self._robot.data.root_quat_w.torch)
        # Commands update after physics; latch the trigger for the upcoming physics interval.
        self._flip_active.copy_(self.command_manager.get_command("flip")[:, 0].bool())
        return super().step(action)

    def reset_to(
        self,
        state: dict[str, dict[str, dict[str, torch.Tensor]]],
        env_ids: torch.Tensor | slice | None = slice(None),
        seed: int | None = None,
        is_relative: bool = False,
    ) -> tuple[VecEnvObs, dict]:
        """Reset selected environments to a supplied scene state with zero accumulated rotation.

        Episode buffers are cleared by :meth:`_reset_idx`. The rotation history is then synchronized
        with the restored pose before recording or computing observations, so restoring a state does
        not contribute to the accumulated rotation.
        """
        if env_ids is None:
            env_ids = slice(None)

        # reset state
        self.recorder_manager.record_pre_reset(env_ids)
        if seed is not None:
            self.seed(seed)
        self._reset_idx(env_ids)
        self.scene.reset_to(state, env_ids, is_relative=is_relative)
        self.sim.forward()
        # use the restored pose as the rotation origin
        self._previous_root_quat_w[env_ids] = self._robot.data.root_quat_w.torch[env_ids]

        # update rendering
        if self.has_rtx_sensors and self.cfg.num_rerenders_on_reset > 0:
            for _ in range(self.cfg.num_rerenders_on_reset):
                self.sim.render()
        self.recorder_manager.record_post_reset(env_ids)

        # compute observations
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.extras

    """
    Helper functions.
    """

    def _reset_idx(self, env_ids: torch.Tensor | slice) -> None:
        """Reset selected environments and their flip buffers."""
        # save
        self.previous_flip_succeeded[env_ids] = self.succeeded[env_ids]

        # reset
        super()._reset_idx(env_ids)
        # flip progress
        self.previous_rotation_angle[env_ids] = 0.0
        self._previous_root_quat_w[env_ids] = self._robot.data.root_quat_w.torch[env_ids]
        self._flip_active[env_ids] = False
        self._has_taken_off[env_ids] = False
        self._has_landed[env_ids] = False
        # episode
        self._succeeded[env_ids] = False
        # assistance
        self.assistance_attempted[env_ids] = False
        self.assistance_step[env_ids] = -2

        # metrics
        self.extras["log"]["Metrics/success_rate"] = self.previous_flip_succeeded[env_ids].float().mean()
