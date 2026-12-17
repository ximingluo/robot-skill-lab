# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wheel progress, support, and assistance history for the Go2W pit baseline.

Progress and support follow the M01 pit baseline. State lives in the environment so rewards,
assistance, observations, and curriculum do not depend on reward ordering or enabled weights.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv


class ClimbEnv(ManagerBasedRLEnv):
    """Track wheel progress and platform support for rewards, assistance, and curriculum."""

    def load_managers(self):
        """Initialize climb state before loading the environment managers.

        The scene is available here, so asset and sensor indices can be resolved before the
        observation manager evaluates terms that read these buffers.
        """
        # scene
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_forces"]
        self._feet_contact_ids, _ = self._contact_sensor.find_bodies(self.cfg.feet_body_names, preserve_order=True)
        self._feet_body_ids, _ = self._robot.find_bodies(self.cfg.feet_body_names, preserve_order=True)
        # climb progress
        self.previous_wheel_progress = torch.zeros(self.num_envs, 4, device=self.device)
        # episode
        self._succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._best_progress = torch.zeros(self.num_envs, device=self.device)
        # assistance
        self.assistance_attempted = torch.zeros_like(self._succeeded)
        self.assistance_step = torch.full((self.num_envs,), -2, dtype=torch.long, device=self.device)
        self.pending_rotation = torch.zeros_like(self._succeeded)
        self.turn_steps = torch.zeros_like(self.assistance_step)
        super().load_managers()

    """
    Properties.
    """

    @property
    def pit_envs(self):
        """Return the mask of environments assigned to pit terrain."""
        return self.command_manager.get_term("base_velocity").pit_envs

    @property
    def feet_position(self):
        """Return wheel-center positions in the world frame. Shape is (num_envs, 4, 3)."""
        return self._robot.data.body_pos_w.torch[:, self._feet_body_ids]

    @property
    def edge_distance(self):
        """Return signed horizontal distance beyond the pit edge, in meters."""
        offsets = (self.feet_position[..., :2] - self.scene.env_origins[:, None, :2]).abs()
        platform_width = self.scene.terrain.cfg.terrain_generator.sub_terrains["pits"].platform_width
        return offsets.amax(dim=-1) - platform_width / 2

    @property
    def lift_ratio(self):
        """Return wheel-bottom height above the pit floor, normalized by pit depth."""
        floor = self.scene.env_origins[:, 2:3]
        # The generated pit's upper surface is world Z = 0.
        return (self.feet_position[..., 2] - self.cfg.wheel_radius - floor) / (-floor).clamp_min(1e-6)

    @property
    def wheel_progress(self):
        """Return normalized wheel lift weighted by proximity to the pit edge."""
        proximity = (1.0 + self.edge_distance / 0.3).clamp(0.0, 1.0)
        return self.lift_ratio.clamp(0.0, 1.0) * proximity * self.pit_envs[:, None]

    @property
    def before_success(self):
        """Include the first successful step so the final lift still earns progress."""
        return self.pit_envs & ~self._succeeded

    @property
    def best_progress(self):
        """Return the highest summed wheel progress reached during the episode."""
        return torch.maximum(self._best_progress, self.wheel_progress.sum(dim=-1))

    @property
    def feet_on_tile(self):
        """Return a per-wheel mask for the terrain tile where the episode started."""
        offsets = (self.feet_position[..., :2] - self.scene.env_origins[:, None, :2]).abs()
        size = self.scene.terrain.cfg.terrain_generator.size
        return (offsets < offsets.new_tensor(size) / 2).all(dim=-1)

    @property
    def on_platform(self):
        """All four wheels supported on the upper surface of their original tile."""
        ground = torch.stack(
            [self.scene[name].data.ray_hits_w.torch[:, 0, 2] for name in self.cfg.foot_scanners], dim=-1
        )
        force_z = self._contact_sensor.data.net_forces_w.torch[:, self._feet_contact_ids, 2]
        on_top = (self.edge_distance >= 0.0) & self.feet_on_tile & (ground.abs() < 0.01)
        supported = (force_z > 1.0) & (self.feet_position[..., 2] >= self.cfg.wheel_radius - 0.02)
        return (on_top & supported).all(dim=-1) & self.pit_envs

    @property
    def succeeded(self):
        """Return four-wheel platform success, latched until reset."""
        return self._succeeded | self.on_platform

    @property
    def first_success(self):
        """Return platform success only before it has been stored in the episode history."""
        return self.on_platform & ~self._succeeded

    """
    Operations.
    """

    def step(self, action):
        """Advance one control step after storing the previous task state."""
        self.previous_wheel_progress.copy_(self.wheel_progress)
        self._best_progress.copy_(self.best_progress)
        self._succeeded.copy_(self.succeeded)
        return super().step(action)

    """
    Helper functions.
    """

    def _reset_idx(self, env_ids):
        """Reset selected environments and record their episode outcomes."""
        # save
        pit = self.pit_envs[env_ids]
        success = (self.succeeded[env_ids] & pit).float().sum() / pit.sum().clamp_min(1)
        unassisted = (
            self.succeeded[env_ids] & pit & (self.assistance_step[env_ids] < 0)
        ).float().sum() / pit.sum().clamp_min(1)

        # reset
        super()._reset_idx(env_ids)
        self.previous_wheel_progress[env_ids] = 0.0
        self._best_progress[env_ids] = 0.0
        self._succeeded[env_ids] = False
        # assistance
        self.assistance_attempted[env_ids] = False
        self.assistance_step[env_ids] = -2
        self.pending_rotation[env_ids] = False
        self.turn_steps[env_ids] = 0

        # metrics
        self.extras["log"]["Metrics/success_rate"] = success
        self.extras["log"]["Metrics/unassisted_success_rate"] = unassisted
