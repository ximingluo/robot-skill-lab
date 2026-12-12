# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment-owned support and balance state."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv


class BalanceEnv(ManagerBasedRLEnv):
    """Track support and uninterrupted balance independently of reward evaluation."""

    def load_managers(self):
        """Initialize balance state before loading the environment managers.

        The scene is available here, so asset and sensor indices can be resolved before the
        observation manager evaluates terms that read these buffers.
        """
        # scene
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_forces"]
        self._feet_contact_ids, _ = self._contact_sensor.find_bodies(self.cfg.feet_body_names, preserve_order=True)
        # balance progress
        self._balance_time = torch.zeros(self.num_envs, device=self.device)
        # episode
        self._succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # assistance
        self.assistance_attempted = torch.zeros_like(self._succeeded)
        self.assistance_step = torch.full((self.num_envs,), -2, dtype=torch.long, device=self.device)
        super().load_managers()

    """
    Properties.
    """

    @property
    def feet_contact(self):
        """Contact flags in FL, FR, RL, RR order."""
        forces = self._contact_sensor.data.net_forces_w.torch[:, self._feet_contact_ids]
        return torch.linalg.vector_norm(forces, dim=-1) > 1.0

    @property
    def is_balanced(self):
        """Non-support feet clear of contact and target orientation during the holding phase."""
        command = self.command_manager.get_term("balance")
        feet_clear = ~self.feet_contact[:, ~command.support_mask].any(dim=1)
        error = (self._robot.data.projected_gravity_b.torch - command.target_gravity).square().sum(dim=-1)
        return command.holding & feet_clear & (error < 0.1)

    @property
    def balance_time(self):
        """Continuous valid balance duration in seconds. Shape is (num_envs,).

        This duration measures sustained balance for the success metric and critic observation.
        The first 0.5 s after assistance is excluded to avoid immediately counting balance
        produced by the impulse. This is a fixed waiting window, not a physical settling test.

        Time accumulates only while the foot-clearance and orientation conditions remain satisfied
        and the waiting window has passed. Otherwise it resets to zero rather than pausing.
        Reading this property does not change history; ``step()`` stores the returned duration
        in ``_balance_time`` before advancing physics.
        """
        # Count unassisted balance immediately; after assistance, wait more than 0.5 s.
        released = (self.assistance_step < 0) | ((self.common_step_counter - self.assistance_step) * self.step_dt > 0.5)
        # Extend the uninterrupted hold by one control step, or restart timing after a break.
        return torch.where(self.is_balanced & released, self._balance_time + self.step_dt, 0.0)

    @property
    def succeeded(self):
        """Return whether valid balance has lasted one second, latched until reset."""
        return self._succeeded | (self.balance_time >= 1.0)

    @property
    def first_success(self):
        """Return success only before it has been stored in the episode history."""
        return self.succeeded & ~self._succeeded

    """
    Operations.
    """

    def step(self, action):
        """Advance one control step after storing the previous task state."""
        self._succeeded.copy_(self.succeeded)
        self._balance_time.copy_(self.balance_time)
        return super().step(action)

    """
    Helper functions.
    """

    def _reset_idx(self, env_ids):
        """Reset selected environments and record their episode outcomes."""
        # save
        success = self.succeeded[env_ids].float().mean()

        # reset
        super()._reset_idx(env_ids)
        self._balance_time[env_ids] = 0.0
        self._succeeded[env_ids] = False
        # assistance
        self.assistance_attempted[env_ids] = False
        self.assistance_step[env_ids] = -2

        # metrics
        self.extras["log"]["Metrics/success_rate"] = success
