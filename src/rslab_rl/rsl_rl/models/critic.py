# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged value model with a terrain encoder shared with the actor."""

import weakref

import torch
from rsl_rl.models import MLPModel


class Critic(MLPModel):
    """Combine privileged observations with the actor's terrain representation.

    The actor owns the shared modules. A non-owning reference keeps their
    parameters registered once for optimization, gradient clipping, and saving.
    Value-loss gradients still flow through the shared encoder.
    """

    def __init__(self, obs, obs_groups, obs_set, output_dim, encoder_output_dim=64, cts_latent_dim=0, **kwargs):
        self.encoder_output_dim = encoder_output_dim
        self.cts_latent_dim = cts_latent_dim
        self._actor_ref = None
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)

    def share_encoders(self, actor):
        encoder_output_dim = sum(cfg.get("output_dim", 64) for cfg in actor.input_configs.values())
        if encoder_output_dim != self.encoder_output_dim:
            raise ValueError("Actor terrain features must match the critic's encoder_output_dim.")
        self._actor_ref = weakref.ref(actor)

    def _get_latent_dim(self):
        return self.obs_dim + self.encoder_output_dim + self.cts_latent_dim

    def get_latent(self, obs, masks=None, hidden_state=None):
        privileged_features = super().get_latent(obs, masks, hidden_state)
        actor = self._actor_ref() if self._actor_ref is not None else None
        if actor is None:
            raise RuntimeError("Critic must share encoders with an actor before its first forward pass.")
        # Actor and critic share this graph, so both losses train the encoder.
        cached = actor.encoder_cache
        # Consume once: a later critic call must not reuse features from before
        # an optimizer step. The local reference keeps this forward's graph alive.
        actor.clear_encoder_cache()
        if cached is not None and cached[0] is obs:
            terrain_features = cached[1]
        else:
            # At rollout end, GAE needs V(next_obs) without an actor forward on
            # next_obs. This path must encode it using the same observable query
            # as the actor; privileged inputs only enter the value head.
            proprioception = actor.obs_normalizer(actor._get_policy_observations(obs))
            terrain_features = actor._encode_observations(obs, proprioception)
        features = [privileged_features, *terrain_features]
        if self.cts_latent_dim:
            # Condition value estimates on the latent used by this policy path.
            # Encoder updates belong to the policy gradient and distillation losses.
            features.append(actor.networks["cts"].get_policy_features(obs).detach())
        return torch.cat(features, dim=-1)
