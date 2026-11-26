# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An RSL-RL policy with independently mounted auxiliary networks."""

import copy
import math

import torch
from rsl_rl.models import MLPModel
from torch import nn

from .base import HistorySelector
from .cse import CSE
from .cts import CTS
from .rma import RMA

NETWORK_REGISTRY = {"cse": CSE, "rma": RMA, "cts": CTS}


class Actor(MLPModel):
    """Concatenate observable inputs and independently computed auxiliary features."""

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        cse=None,
        rma=None,
        cts=None,
        activation="elu",
        history_length=5,
        **kwargs,
    ):
        # MLPModel calls our _get_latent_dim() while building its policy MLP.
        # Create networks locally to obtain their output sizes before that call;
        # assigning them to self must wait until nn.Module has been initialized.
        self.history_length = history_length
        configs = {"cse": cse, "rma": rma, "cts": cts}
        networks = self._build_networks(obs, configs)
        self.auxiliary_feature_dim = sum(module.output_dim for module in networks.values())

        # ModuleDict registers auxiliary parameters for .to(), train/eval, and state_dict().
        super().__init__(obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs)
        self.networks = nn.ModuleDict(networks)

        # Record the observable input layout used when exporting the whole policy.
        self._configure_export_inputs(obs)

    @staticmethod
    def _build_networks(obs, configs):
        networks = {}
        for name, cfg in configs.items():
            if cfg is not None and cfg["enabled"]:
                networks[name] = NETWORK_REGISTRY[name](obs, cfg)
        return networks

    def _configure_export_inputs(self, obs):
        # Export consumes one tensor: [actor groups | additional estimator groups].
        # Preserve group order and include a shared estimator input only once.
        # The caller must pack observations in this order with the environment's
        # existing scaling/history layout; each estimator owns its preprocessing.
        self.export_obs_groups = list(self.obs_groups)
        for module in self.networks.values():
            if module.input_group not in self.export_obs_groups:
                self.export_obs_groups.append(module.input_group)

        self.export_obs_dims = {name: math.prod(obs[name].shape[1:]) for name in self.export_obs_groups}

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        # MLPModel invokes this after nn.Module initialization. The environment owns
        # the only history buffer; these modules are stateless recent-frame views.
        self.history_selectors = nn.ModuleDict(
            {name: HistorySelector(obs[name].shape[1:], self.history_length) for name in groups}
        )
        return groups, sum(selector.output_dim for selector in self.history_selectors.values())

    def _get_policy_observations(self, obs):
        return torch.cat([self.history_selectors[name](obs[name]) for name in self.obs_groups], dim=-1)

    def _get_latent_dim(self):
        return self.obs_dim + self.auxiliary_feature_dim

    def get_latent(self, obs, masks=None, hidden_state=None):
        # Upstream observation normalization applies only to the actor's own inputs.
        actor_features = self.obs_normalizer(self._get_policy_observations(obs))
        parts = [actor_features]

        # Teacher features retain PPO gradients; estimated features stop them.
        # Each network implements that boundary in get_policy_features().
        for module in self.networks.values():
            parts.append(module.get_policy_features(obs))

        return torch.cat(parts, dim=-1)

    def update_normalization(self, obs):
        # RSL-RL invokes this after all PPO epochs. Keep statistics fixed during
        # rollout and PPO so recomputed action probabilities use the same inputs.
        # Auxiliary supervision then uses the updated statistics for the next rollout.
        if self.obs_normalization:
            self.obs_normalizer.update(self._get_policy_observations(obs))
        for module in self.networks.values():
            module.update_normalization(obs)

    def get_auxiliary_networks(self):
        return self.networks

    def as_jit(self):
        # Deployment uses only estimators, even if training currently uses a teacher.
        # The exported graph contains no privileged encoder or environment routing mask.
        return PolicyExporter(self)

    def as_onnx(self, verbose=False):
        exported = self.as_jit()
        exported.verbose = verbose
        return exported


class PolicyExporter(nn.Module):
    """Deterministic policy graph shared by TorchScript and ONNX export."""

    is_recurrent = False
    policy_slices: list[tuple[int, int]]
    estimator_slices: list[tuple[int, int]]

    def __init__(self, model):
        super().__init__()
        # Copy inference modules so export-time device changes do not mutate training.
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

        # Slice offsets follow the actor's export_obs_dims insertion order.
        self.estimators = self._build_estimators(model)

    def _build_estimators(self, model):
        offsets = {}
        self.input_size = 0
        for group, size in model.export_obs_dims.items():
            offsets[group] = (self.input_size, self.input_size + size)
            self.input_size += size

        self.policy_inputs = nn.ModuleList(copy.deepcopy(model.history_selectors[group]) for group in model.obs_groups)
        self.policy_slices = [offsets[group] for group in model.obs_groups]
        self.estimator_slices = []
        estimators = []
        for module in model.get_auxiliary_networks().values():
            self.estimator_slices.append(offsets[module.input_group])
            estimators.append(copy.deepcopy(nn.Sequential(module.history_selector, module.estimator)))
        return nn.ModuleList(estimators)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Reproduce the actor input using observable predictions only.
        # Iterate ModuleLists directly so TorchScript can resolve each module;
        # use the same index to retrieve its slice of the packed observations.
        policy_inputs = []
        for index, selector in enumerate(self.policy_inputs):
            start, end = self.policy_slices[index]
            policy_inputs.append(selector(obs[:, start:end]))
        policy_obs = torch.cat(policy_inputs, dim=-1)
        parts = [self.obs_normalizer(policy_obs)]
        for index, estimator in enumerate(self.estimators):
            start, end = self.estimator_slices[index]
            parts.append(estimator(obs[:, start:end]))

        # Convert policy output to deterministic deployment actions.
        latent = torch.cat(parts, dim=-1)
        output = self.mlp(latent)
        return self.deterministic_output(output)

    @torch.jit.export
    def reset(self) -> None:
        # RSL-RL export interface: this feed-forward policy has no recurrent state.
        pass

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self):
        return ["observations"]

    @property
    def output_names(self):
        return ["actions"]
