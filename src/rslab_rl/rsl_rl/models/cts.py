# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Independent concurrent teacher/student network and group training behavior."""

import torch

from .base import TeacherStudentNetwork


class CTS(TeacherStudentNetwork):
    """Train a shared policy on separate teacher-driven and student-driven environments."""

    # Routing identity lives in rollout storage, not in shuffled sample positions.
    mask_key = "cts_teacher_mask"

    def __init__(self, obs, cfg):
        super().__init__(obs, cfg)
        # A buffer follows model device moves but is not optimized. Rebuild the mask
        # for the current environment count instead of restoring it from a checkpoint.
        self.register_buffer("teacher_mask", torch.empty(0, 1, dtype=torch.bool), persistent=False)

    def configure_rollout(self, num_envs, device):
        num_teachers = int(num_envs * self.cfg["teacher_fraction"])
        num_students = num_envs - num_teachers

        # Spread students across contiguous terrain ranges so both paths see each
        # terrain type. Select the last environment in each evenly spaced interval.
        student_env_ids = torch.linspace(0, num_envs, num_students + 1, device=device)[1:].long() - 1
        self.teacher_mask = torch.ones(num_envs, 1, device=device, dtype=torch.bool)
        self.teacher_mask[student_env_ids] = False

    def prepare_observations(self, obs):
        # Store group identity with each transition. Mini-batch position cannot be
        # used to recover environment identity after rollout flattening and shuffling.
        observations = obs.clone(recurse=False)
        observations[self.mask_key] = self.teacher_mask
        return observations

    def get_policy_features(self, obs):
        student_latent = self(obs).detach()

        # Teacher rows retain encoder gradients; student rows train only the shared
        # policy through PPO. The student encoder has its own supervised optimizer.
        if self.training:
            teacher_latent = self.encode_privileged(obs)
            teacher_mask = obs[self.mask_key].bool()
            return torch.where(teacher_mask, teacher_latent, student_latent)

        return student_latent

    def process_advantages(self, advantages):
        # PPO takes one pooled mean. For a group occupying fraction p of the rollout,
        # multiplying its advantages by 1/p makes its contribution a group mean.
        # Thus teacher/student policy losses have equal group weight even at a 3:1
        # environment ratio. Positive scaling commutes with PPO's clipped surrogate;
        # value loss, entropy, and adaptive KL still use the upstream pooled means.
        for mask in (self.teacher_mask[:, 0], ~self.teacher_mask[:, 0]):
            group_advantages = advantages[:, mask]  # [time, selected_envs, 1]
            mean = group_advantages.mean()
            std = group_advantages.std(unbiased=False)
            normalized_advantages = (group_advantages - mean) / (std + 1e-8)

            group_fraction = mask.float().mean()
            advantages[:, mask] = normalized_advantages / group_fraction

    def select_training_observations(self, obs):
        # Distill on states visited by the student, using teacher latents evaluated
        # at those same states. This matches the student's own rollout distribution.
        student_mask = ~obs[self.mask_key].squeeze(-1)
        return obs[student_mask]
