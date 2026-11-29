# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO host for explicit estimation, latent adaptation, and optional CTS routing."""

from itertools import chain

import torch
from rsl_rl.algorithms import PPO as BasePPO
from rsl_rl.utils import resolve_optimizer
from torch import nn

from ..models.actor import NETWORK_REGISTRY
from ..models.critic import Critic


class PPO(BasePPO):
    """Run upstream PPO, then supervised updates for each mounted network."""

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        # RolloutStorage allocates tensors from the initial observation schema.
        # Declare routing-mask fields here so they are stored with each transition
        # and remain aligned with observations when PPO shuffles mini-batches.
        obs = PPO._add_routing_fields(obs, env.num_envs, cfg["actor"], device)
        if cfg["actor"]["cts"]["enabled"]:
            cfg["critic"]["class_name"] = "rslab_rl.rsl_rl.models.critic:Critic"
            cfg["critic"]["encoder_output_dim"] = sum(
                branch.get("output_dim", 64) for branch in cfg["actor"]["input_branches"].values()
            )
            cfg["critic"]["cts_latent_dim"] = cfg["actor"]["cts"]["latent_dim"]
        return BasePPO.construct_algorithm(obs, env, cfg, device)

    @staticmethod
    def _add_routing_fields(obs, num_envs, actor_cfg, device):
        # Copy the TensorDict container, sharing existing tensors; only new keys change.
        obs = obs.clone(recurse=False)
        for name, network_type in NETWORK_REGISTRY.items():
            network_cfg = actor_cfg[name]
            if network_cfg["enabled"] and network_type.mask_key is not None:
                obs[network_type.mask_key] = torch.zeros(num_envs, 1, device=device, dtype=torch.bool)
        return obs

    def __init__(self, actor, critic, storage, optimizer="adam", **kwargs):
        if isinstance(critic, Critic):
            critic.share_encoders(actor)

        # Keep upstream PPO responsible for storage, critic, and policy optimization.
        super().__init__(actor, critic, storage, optimizer=optimizer, **kwargs)

        # Auxiliary estimators have separate rollout state and optimizers.
        self._configure_networks(storage.observations.batch_size[1])
        self._create_optimizers(optimizer)

        self.completed_updates = 0
        self._set_network_iteration()

    def _configure_networks(self, num_envs):
        for module in self._raw_actor.get_auxiliary_networks().values():
            module.configure_rollout(num_envs, self.device)

    def _create_optimizers(self, optimizer):
        # Split parameter ownership: PPO updates the actor, critic, and teacher encoders;
        # each supervised optimizer updates only its estimator. Use parameter identity
        # rather than module names because both sets live inside the same actor.
        self.auxiliary_optimizers = {}
        estimator_parameter_ids = set()
        for name, module in self._raw_actor.get_auxiliary_networks().items():
            parameters = list(module.estimator.parameters())
            estimator_parameter_ids.update(id(parameter) for parameter in parameters)
            self.auxiliary_optimizers[name] = torch.optim.Adam(parameters, lr=module.cfg["learning_rate"])

        # The remaining actor parameters include the policy and privileged encoders.
        policy_parameters = (
            parameter for parameter in self._raw_actor.parameters() if id(parameter) not in estimator_parameter_ids
        )
        self.optimizer = resolve_optimizer(optimizer)(
            chain(policy_parameters, self._raw_critic.parameters()), lr=self.learning_rate
        )

    def _set_network_iteration(self):
        for module in self._raw_actor.get_auxiliary_networks().values():
            module.set_iteration(self.completed_updates)

    def act(self, obs):
        for module in self._raw_actor.get_auxiliary_networks().values():
            obs = module.prepare_observations(obs)

        return super().act(obs)

    def compute_returns(self, obs):
        # Upstream GAE computes returns and advantages before network-specific weighting.
        for module in self._raw_actor.get_auxiliary_networks().values():
            obs = module.prepare_observations(obs)
        super().compute_returns(obs)

        for module in self._raw_actor.get_auxiliary_networks().values():
            module.process_advantages(self.storage.advantages)

    def update(self):
        # In RSL-RL 5.5.1, RolloutStorage.clear() resets the write cursor only.
        # Flatten [time, env] into one sample dimension and keep the tensors alive
        # across PPO.update(); supervision runs before the next rollout overwrites them.
        observations = self.storage.observations.flatten(0, 1)

        # Keep estimators fixed throughout PPO: changing their predictions mid-update
        # would change the actor inputs used to recompute rollout action probabilities.
        self._clear_auxiliary_gradients()
        losses = super().update()

        # Then fit each estimator on the samples selected by its own network.
        losses.update(self._update_auxiliary_networks(observations))

        # Input schedules take effect at the start of the next rollout.
        self.completed_updates += 1
        self._set_network_iteration()
        return losses

    def _clear_auxiliary_gradients(self):
        # PPO clips actor.parameters(), which includes all registered estimators.
        # Excluding an estimator from the PPO optimizer does not exclude its stale
        # .grad tensors from that norm, so clear supervised gradients explicitly.
        for optimizer in self.auxiliary_optimizers.values():
            optimizer.zero_grad(set_to_none=True)

    def _update_auxiliary_networks(self, observations):
        losses = {}
        for name, module in self._raw_actor.get_auxiliary_networks().items():
            samples = module.select_training_observations(observations)
            losses[name] = self._update_auxiliary(name, module, samples)
        return losses

    def _update_auxiliary(self, name, module, observations):
        optimizer = self.auxiliary_optimizers[name]
        batch_size = observations.batch_size[0]
        num_epochs = module.cfg["num_epochs"]
        total_loss = 0.0

        # Supervised mini-batches. Weight logged losses by sample count because
        # tensor_split can produce uneven chunks; each network returns a mean loss.
        for _ in range(num_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for batch_indices in indices.tensor_split(self.num_mini_batches):
                batch = observations[batch_indices]
                loss = self._optimize_auxiliary_batch(module, optimizer, batch)
                total_loss += loss * batch_indices.numel()

        # Do not carry supervised gradients into the next PPO gradient-clipping norm.
        optimizer.zero_grad(set_to_none=True)
        return total_loss / (batch_size * num_epochs)

    def _optimize_auxiliary_batch(self, module, optimizer, observations):
        loss = module.compute_loss(observations)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(module.estimator.parameters(), self.max_grad_norm)
        optimizer.step()

        return loss.item()

    def save(self):
        saved = super().save()

        # Network weights already reside in the actor state_dict. Save separate
        # optimizer states and the completed-update count used by input schedules.
        # This count tracks rollout/update cycles, not simulator steps or supervised epochs.
        saved["auxiliary_updates"] = self.completed_updates
        saved["auxiliary_optimizers"] = {name: opt.state_dict() for name, opt in self.auxiliary_optimizers.items()}
        return saved

    def load(self, loaded_dict, load_cfg=None, strict=True):
        # Delegate model weights and PPO state to the upstream loader.
        restore_iteration = super().load(loaded_dict, load_cfg, strict)

        # Follow RSL-RL's partial-load selection. Restoring actor weights also restores
        # their input-schedule position, even when the caller starts a fresh optimizer
        # or resets the runner's iteration counter for a new logging session.
        if load_cfg is None or load_cfg.get("optimizer"):
            self._load_auxiliary_optimizers(loaded_dict["auxiliary_optimizers"])
        if load_cfg is None or load_cfg.get("actor"):
            self.completed_updates = loaded_dict["auxiliary_updates"]

        self._set_network_iteration()
        return restore_iteration

    def _load_auxiliary_optimizers(self, states):
        for name, optimizer in self.auxiliary_optimizers.items():
            optimizer.load_state_dict(states[name])
