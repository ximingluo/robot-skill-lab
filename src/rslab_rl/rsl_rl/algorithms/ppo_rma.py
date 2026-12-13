# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged PPO followed by on-policy adaptation with a frozen controller."""

import torch

from .ppo import PPO


class RMAPPO(PPO):
    """Own the two-stage training schedule independently of the feature model."""

    @property
    def is_adaptation_phase(self):
        network = self._raw_actor.get_auxiliary_networks()["rma"]
        return self.completed_updates >= network.cfg["teacher_iterations"]

    def _set_network_iteration(self):
        super()._set_network_iteration()
        self._configure_training_phase()

    def _configure_training_phase(self):
        network = self._raw_actor.get_auxiliary_networks()["rma"]
        network.use_teacher = not self.is_adaptation_phase

        if self.is_adaptation_phase:
            # Other auxiliary networks and terrain branches are part of the fixed
            # controller too. Only the RMA adapter may change its parameters.
            self._raw_actor.requires_grad_(False)
            self._raw_critic.requires_grad_(False)
            self._raw_actor.eval()
            self._raw_critic.eval()
            network.estimator.requires_grad_(True)
            network.estimator.train()
        else:
            network.estimator.requires_grad_(False)

    def train_mode(self):
        super().train_mode()
        self._configure_training_phase()

    def process_env_step(self, obs, rewards, dones, extras):
        super().process_env_step(obs, rewards, dones, extras)

        # Compute diagnostics once per rollout using the final step across all environments.
        if self.storage.step != self.storage.num_transitions_per_env:
            return

        metrics = self._teacher_metrics(self.storage.observations[-1])
        # RSL-RL preserves metric names in step extras and prefixes update() outputs with Loss/.
        key = "episode" if "episode" in extras else "log"
        extras[key] = {**extras.get(key, {}), **metrics}

    @torch.no_grad()
    def _teacher_metrics(self, obs):
        """Measure teacher variation and its effect on deterministic actions in both phases."""
        rma = self._raw_actor.get_auxiliary_networks()["rma"]
        latent = rma.encode_privileged(obs)
        return {
            "RMA/latent_std": rma.latent_std(latent),
            "RMA/effective_rank": rma.effective_rank(latent),
            "RMA/action_sensitivity": self._action_sensitivity(obs, latent),
        }

    def _action_sensitivity(self, obs, latent):
        """Measure how strongly the actor responds to differences in teacher latents.

        Evaluate the deterministic policy twice on the same observations. First use
        each environment's teacher latent, then give every environment the batch
        mean latent. Both training phases use the teacher for this comparison, even
        when the student controls the rollout.

        A small change can mean the latents are nearly identical or the actor is
        insensitive to their differences. Check latent_std to distinguish these
        cases. A large change shows that the latent affects actions, but does not
        establish whether it improves task performance.

        Args:
            obs: Observations from one rollout step across parallel environments.
            latent: Teacher outputs for those observations, shaped (num_envs, latent_dim).

        Returns:
            Scalar tensor of the root mean square action difference over all
            environments and action dimensions, in policy output units.
        """
        actor = self._raw_actor
        rma = actor.get_auxiliary_networks()["rma"]

        # Share observation tensors, but add the latent override only to this temporary TensorDict.
        inputs = obs.clone(recurse=False)

        inputs[rma.latent_key] = latent
        actions = actor(inputs)

        inputs[rma.latent_key] = latent.mean(dim=0).expand_as(latent)
        mean_actions = actor(inputs)

        actor.clear_encoder_cache()
        return (actions - mean_actions).square().mean().sqrt()

    def compute_returns(self, obs):
        if not self.is_adaptation_phase:
            super().compute_returns(obs)

    def update(self):
        if not self.is_adaptation_phase:
            return super().update()

        # Rollouts use the adapter's predictions. Fit the fixed teacher's targets
        # at these visited states, without PPO or observation-statistics updates.
        observations = self.storage.observations.flatten(0, 1)
        network = self._raw_actor.get_auxiliary_networks()["rma"]
        loss = self._update_auxiliary("rma", network, observations)
        self.storage.clear()
        self.completed_updates += 1
        return {"rma": loss}

    def _update_auxiliary_networks(self, observations):
        # During teacher PPO, other mounted modules keep their normal training;
        # RMA supervision starts only after the controller has been frozen.
        losses = {}
        for name, module in self._raw_actor.get_auxiliary_networks().items():
            if name == "rma":
                continue
            samples = module.select_training_observations(observations)
            losses[name] = self._update_auxiliary(name, module, samples)
        return losses
