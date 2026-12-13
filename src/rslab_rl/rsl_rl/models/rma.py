# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Two-stage RMA: privileged policy learning followed by frozen-policy adaptation."""

import torch

from ..modules.tcn import TCNEncoder
from .base import TeacherStudentNetwork


class RMA(TeacherStudentNetwork):
    """Train the teacher first, then fit a history estimator with the policy frozen."""

    latent_key = "rma_latent"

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
        # Only the action sensitivity check supplies this key to bypass teacher/student selection.
        if self.latent_key in obs:
            return obs[self.latent_key]

        # Phase one trains the policy and privileged encoder, without fitting the TCN.
        if self.training and self.use_teacher:
            return self.encode_privileged(obs)

        # Phase two collects fresh trajectories using estimated latents and a frozen
        # policy. The fixed teacher supplies targets at these student-visited states.
        # Deployment also uses this observable-only path.
        return self(obs).detach()

    @staticmethod
    def latent_std(latent):
        """Measure how much teacher latents vary across parallel environments at one step.

        Take the L2 norm of the per-feature population standard deviations.
        This equals the root mean square distance from the batch mean latent.

        A value near zero means the teacher produced nearly identical vectors for
        this batch. Check that the environments differ before inferring collapse.
        A large spread alone does not show whether the actor uses the variation.

        Args:
            latent: Teacher outputs of shape (num_envs, latent_dim).

        Returns:
            Scalar tensor of total spread, or zero for a single environment.
        """
        return latent.std(dim=0, correction=0).norm()

    @staticmethod
    def effective_rank(latent):
        """Measure how evenly teacher latent variance is distributed across directions.

        Normalize the eigenvalues of the sample covariance by their sum to obtain
        the fraction of variance along each principal direction. The exponential
        of the Shannon entropy of these fractions gives the effective rank.

        A rank of one means all variation lies along one direction. Equal variance
        along k directions and zero variance elsewhere gives rank k. Even tiny
        fluctuations can have high effective rank, so interpret it alongside
        latent_std when checking for representation collapse.

        Args:
            latent: Teacher outputs of shape (num_envs, latent_dim).

        Returns:
            Scalar tensor of effective rank, defined as zero when all latents agree.
        """
        # Subtract a reference first so identical rows give exactly zero variance.
        centered = latent - latent[:1]
        centered = centered - centered.mean(dim=0)
        covariance = centered.T @ centered / max(len(latent) - 1, 1)

        # Each eigenvalue contributes a fraction of the total variance.
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        variance = eigenvalues.sum()
        probabilities = eigenvalues / variance.clamp_min(torch.finfo(latent.dtype).tiny)

        # A constant latent has no active directions, even though exp(0) is one.
        entropy = torch.special.entr(probabilities).sum()
        return torch.where(variance > 0, entropy.exp(), 0.0)
