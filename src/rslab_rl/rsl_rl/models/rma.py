# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Two-stage RMA: privileged policy learning followed by frozen-policy adaptation."""

from ..modules.tcn import TCNEncoder
from .base import TeacherStudentNetwork


class RMA(TeacherStudentNetwork):
    """Train the teacher first, then fit a history estimator with the policy frozen."""

    def __init__(self, obs, cfg):
        super().__init__(obs, cfg)
        self.use_teacher = True

    def _build_estimator(self, cfg):
        return TCNEncoder(
            frame_dim=self.history_selector.frame_dim,
            history_length=self.history_selector.history_length,
            latent_dim=self.output_dim,
        )

    def get_policy_features(self, obs):
        # Phase one trains the policy and privileged encoder, without fitting the TCN.
        if self.training and self.use_teacher:
            return self.encode_privileged(obs)

        # Phase two collects fresh trajectories using estimated latents and a frozen
        # policy. The fixed teacher supplies targets at these student-visited states.
        # Deployment also uses this observable-only path.
        return self(obs).detach()
