# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged PPO followed by on-policy adaptation with a frozen controller."""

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
