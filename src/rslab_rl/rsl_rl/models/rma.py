# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Latent adaptation with its own teacher/student networks and input schedule.

Student supervision starts immediately; policy PPO continues after switching to
student input. This is a concurrent variant, not original frozen-policy RMA.
"""

from ..modules.tcn import TCNEncoder
from .base import TeacherStudentNetwork


class RMA(TeacherStudentNetwork):
    """Switch the policy from privileged to estimated latents after a PPO warm-up."""

    def __init__(self, obs, cfg):
        super().__init__(obs, cfg)
        self.iteration = 0

    def _build_estimator(self, cfg):
        return TCNEncoder(
            frame_dim=self.history_selector.frame_dim,
            history_length=self.history_selector.history_length,
            latent_dim=self.output_dim,
        )

    def set_iteration(self, iteration):
        self.iteration = iteration

    def get_policy_features(self, obs):
        # iteration counts completed PPO updates. During warm-up, policy gradients
        # train the privileged encoder while the student learns by supervised regression.
        if self.training and self.iteration < self.cfg["teacher_iterations"]:
            return self.encode_privileged(obs)

        # After the switch, PPO continues training the policy on student latents.
        # The teacher loses its PPO gradient path but remains the supervision target.
        # eval() always takes this observable-only branch, regardless of iteration.
        return self(obs).detach()
