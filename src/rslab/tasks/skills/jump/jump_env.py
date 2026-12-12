# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment state for a single commanded jump."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi


class JumpEnv(ManagerBasedRLEnv):
    """Expose current physics and latched flight history without modifying state in rewards."""

    def load_managers(self):
        """Initialize jump state before loading the environment managers.

        The scene is available here, so asset and sensor indices can be resolved before the
        observation manager evaluates terms that read these buffers.
        """
        # scene
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_forces"]
        self._feet_contact_ids, _ = self._contact_sensor.find_bodies(self.cfg.feet_body_names, preserve_order=True)
        # jump progress
        self._active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._has_taken_off = torch.zeros_like(self._active)
        self._has_landed = torch.zeros_like(self._active)
        self._landing_position = torch.zeros(self.num_envs, 2, device=self.device)
        self._peak_height = torch.zeros(self.num_envs, device=self.device)
        self._yaw_rotation = torch.zeros(self.num_envs, device=self.device)
        self._previous_heading = euler_xyz_from_quat(self._robot.data.root_quat_w.torch)[2].clone()
        # episode
        self._succeeded = torch.zeros_like(self._active)
        # assistance
        self.assistance_attempted = torch.zeros_like(self._active)
        self.assistance_step = torch.full((self.num_envs,), -2, dtype=torch.long, device=self.device)
        super().load_managers()

    """
    Properties.
    """

    @property
    def feet_contact_force(self):
        """Net contact force magnitude per foot, in newtons. Shape is (num_envs, 4)."""
        forces = self._contact_sensor.data.net_forces_w.torch[:, self._feet_contact_ids]
        return torch.linalg.vector_norm(forces, dim=-1)

    @property
    def feet_contact(self):
        """Foot contact flags. Shape is (num_envs, 4)."""
        return self.feet_contact_force > 1.0

    @property
    def has_taken_off(self):
        """Float flag for all feet losing contact during the command, latched until reset."""
        return (self._has_taken_off | (self._active & ~self.feet_contact.any(dim=1))).float()

    @property
    def has_landed(self):
        """Any foot contact after takeoff, latched until reset."""
        return self._has_landed | (self._has_taken_off & self.feet_contact.any(dim=1))

    @property
    def landing_position(self):
        """World XY position at first contact; subsequent walking cannot improve the landing score."""
        first_landing = self.has_landed & ~self._has_landed
        return torch.where(first_landing[:, None], self._robot.data.root_pos_w.torch[:, :2], self._landing_position)

    @property
    def peak_height(self):
        """Maximum world-frame base height during the first jump."""
        height = self._robot.data.root_pos_w.torch[:, 2]
        return torch.where(
            self._active & ~self._has_landed, torch.maximum(self._peak_height, height), self._peak_height
        )

    @property
    def yaw_rotation(self):
        """Signed accumulated yaw during the first flight, held after landing.

        Wrap each heading increment at the pi boundary, rather than wrapping the total,
        so complete turns retain their direction and magnitude.
        """
        heading = euler_xyz_from_quat(self._robot.data.root_quat_w.torch)[2]
        increment = wrap_to_pi(heading - self._previous_heading)
        return self._yaw_rotation + increment * (self._has_taken_off & ~self._has_landed)

    @property
    def succeeded(self):
        """First landing near the target, followed by upright four-foot support."""
        command = self.command_manager.get_term("jump")
        error = torch.linalg.vector_norm(self.landing_position - command.target_pos_w, dim=-1)
        upright = self._robot.data.projected_gravity_b.torch[:, 2] < -0.9
        success = self.has_landed & self.feet_contact.all(dim=1) & upright
        success &= (error < 0.2) & (self.peak_height >= command.cfg.target_height - 0.05)
        return self._succeeded | success

    @property
    def first_success(self):
        """Return success only before it has been stored in the episode history."""
        return self.succeeded & ~self._succeeded

    """
    Operations.
    """

    def step(self, action):
        # Store the previous state; properties include the new physics state during reward evaluation.
        """Advance one control step after storing the previous task state."""
        self._yaw_rotation.copy_(self.yaw_rotation)
        self._previous_heading.copy_(euler_xyz_from_quat(self._robot.data.root_quat_w.torch)[2])
        self._landing_position.copy_(self.landing_position)
        self._peak_height.copy_(self.peak_height)
        self._succeeded.copy_(self.succeeded)
        self._has_landed.copy_(self.has_landed)
        self._has_taken_off.copy_(self.has_taken_off)
        self._active.copy_(self.command_manager.get_command("jump")[:, 0].bool())
        return super().step(action)

    """
    Helper functions.
    """

    def _reset_idx(self, env_ids):
        """Reset selected environments and record their episode outcomes."""
        # save
        success = self.succeeded[env_ids].float().mean()
        peak = self.peak_height[env_ids].mean()

        # reset
        super()._reset_idx(env_ids)
        self._active[env_ids] = False
        self._has_taken_off[env_ids] = False
        self._has_landed[env_ids] = False
        self._landing_position[env_ids] = 0.0
        self._peak_height[env_ids] = 0.0
        self._yaw_rotation[env_ids] = 0.0
        self._previous_heading[env_ids] = euler_xyz_from_quat(self._robot.data.root_quat_w.torch[env_ids])[2]
        self._succeeded[env_ids] = False
        # assistance
        self.assistance_attempted[env_ids] = False
        self.assistance_step[env_ids] = -2

        # metrics
        self.extras["log"]["Metrics/success_rate"] = success
        self.extras["log"]["Metrics/peak_height"] = peak
