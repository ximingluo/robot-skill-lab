# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An RSL-RL policy with optional terrain encoding and auxiliary estimation."""

import copy
import math

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from torch import nn

from ..modules.cnn import CNNEncoder
from .ame import AMEEncoder
from .base import HistorySelector
from .cse import CSE
from .cts import CTS
from .rma import RMA

NETWORK_REGISTRY = {"cse": CSE, "rma": RMA, "cts": CTS}
ENCODER_OBS_GROUPS = {"mlp": "height_map", "cnn": "height_map", "ame": "terrain"}


class Actor(MLPModel):
    """Fuse proprioception, terrain features, and independent auxiliary estimates.

    ``input_branches`` maps branch names to encoder configurations. Each entry
    specifies ``type`` (mlp/cnn/ame), an optional ``obs_group``, ``output_dim``
    (default: 64), and encoder-specific arguments. Omit branches or pass an empty
    mapping for a proprioceptive policy without additional input encoders.
    ``obs_groups[obs_set]`` selects proprioception independently. Terrain branches
    consume height grids for MLP/CNN or XY-height grids for AME.
    """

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
        input_branches=None,
        **kwargs,
    ):
        # MLPModel calls our _get_latent_dim() while building its policy MLP.
        # Create networks locally to obtain their output sizes before that call;
        # assigning them to self must wait until nn.Module has been initialized.
        self.input_configs = {name: {"activation": activation, **cfg} for name, cfg in (input_branches or {}).items()}
        # Resolve after CLI overrides, before model sizing and export layout are built.
        # Explicit observation groups remain available for custom input branches.
        for cfg in self.input_configs.values():
            if "obs_group" not in cfg:
                cfg["obs_group"] = ENCODER_OBS_GROUPS[cfg["type"]]

        self.history_length = history_length
        configs = {"cse": cse, "rma": rma, "cts": cts}
        networks = self._build_networks(obs, configs)
        self.auxiliary_feature_dim = sum(module.output_dim for module in networks.values())

        # ModuleDict registers auxiliary parameters for .to(), train/eval, and state_dict().
        super().__init__(obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs)
        self.networks = nn.ModuleDict(networks)
        # Cache (observations, terrain features) for the next critic forward.
        self.encoder_cache = None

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
        # Export packs [actor groups | additional estimator groups | branch groups].
        # Preserve group order and include a shared estimator input only once.
        # The caller must pack observations in this order with the environment's
        # existing scaling/history layout; each estimator owns its preprocessing.
        self.export_obs_groups = list(self.obs_groups)
        for module in self.networks.values():
            if module.input_group not in self.export_obs_groups:
                self.export_obs_groups.append(module.input_group)

        for cfg in self.input_configs.values():
            if cfg["obs_group"] not in self.export_obs_groups:
                self.export_obs_groups.append(cfg["obs_group"])

        self.export_obs_dims = {name: math.prod(obs[name].shape[1:]) for name in self.export_obs_groups}

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        # MLPModel invokes this after nn.Module initialization. The environment owns
        # the only history buffer; these modules are stateless recent-frame views.
        self.history_selectors = nn.ModuleDict(
            {name: HistorySelector(obs[name].shape[1:], self.history_length) for name in groups}
        )
        proprio_dim = sum(selector.output_dim for selector in self.history_selectors.values())
        # MLPModel invokes this hook after nn.Module initialization and before sizing
        # the policy head. Register only configured branches, with their actual widths.
        self.input_shapes = {name: list(obs[cfg["obs_group"]].shape[1:]) for name, cfg in self.input_configs.items()}
        self.encoders = self._build_encoders(proprio_dim)
        return groups, proprio_dim

    def _build_encoders(self, proprio_dim):
        encoders = {}
        for name, cfg in self.input_configs.items():
            encoder_cfg = dict(cfg)
            encoder_type = encoder_cfg.pop("type")
            encoder_cfg.pop("obs_group")
            output_dim = encoder_cfg.pop("output_dim", 64)
            input_shape = self.input_shapes[name]

            if encoder_type == "mlp":
                encoder_cfg.setdefault("hidden_dims", [256, 128])
                encoder = nn.Sequential(nn.Flatten(start_dim=1), MLP(math.prod(input_shape), output_dim, **encoder_cfg))
            elif encoder_type == "cnn":
                encoder = CNNEncoder(input_shape, output_dim, **encoder_cfg)
            elif encoder_type == "ame":
                encoder = AMEEncoder(proprio_dim, output_dim, **encoder_cfg)
            else:
                raise ValueError(f"Unknown input encoder: {encoder_type!r}")
            encoders[name] = encoder
        return nn.ModuleDict(encoders)

    def _encode_observations(self, obs, proprioception):
        features = []
        for name, encoder in self.encoders.items():
            inputs = obs[self.input_configs[name]["obs_group"]]
            if isinstance(encoder, AMEEncoder):
                features.append(encoder(inputs, proprioception))
            else:
                features.append(encoder(inputs))
        return features

    def _get_policy_observations(self, obs):
        return torch.cat([self.history_selectors[name](obs[name]) for name in self.obs_groups], dim=-1)

    def clear_encoder_cache(self):
        self.encoder_cache = None

    def _get_latent_dim(self):
        return (
            self.obs_dim
            + self.auxiliary_feature_dim
            + sum(cfg.get("output_dim", 64) for cfg in self.input_configs.values())
        )

    def get_latent(self, obs, masks=None, hidden_state=None):
        # Release unconsumed features before building the next graph.
        self.clear_encoder_cache()
        # Upstream observation normalization applies only to the actor's own inputs.
        actor_features = self.obs_normalizer(self._get_policy_observations(obs))
        parts = [actor_features]

        # Map features remain on the PPO gradient path; auxiliary supervision does
        # not own this encoder. AME queries use only normalized proprioception.
        encoder_features = self._encode_observations(obs, actor_features)
        parts.extend(encoder_features)
        self.encoder_cache = (obs, encoder_features)

        # Teacher features retain PPO gradients; estimated features stop them.
        # Each network implements that boundary in get_policy_features().
        for module in self.networks.values():
            parts.append(module.get_policy_features(obs))

        return torch.cat(parts, dim=-1)

    def update_normalization(self, obs):
        # Cached features become stale when normalization statistics change.
        self.clear_encoder_cache()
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
    encoder_slices: dict[str, tuple[int, int]]
    input_shapes: dict[str, list[int]]
    encoder_names: list[str]

    def __init__(self, model):
        super().__init__()
        # Copy inference modules so export-time device changes do not mutate training.
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

        # Slice offsets follow the actor's export_obs_dims insertion order.
        self._configure_inputs(model)

    def _configure_inputs(self, model):
        offsets = {}
        self.input_size = 0
        for group, size in model.export_obs_dims.items():
            offsets[group] = (self.input_size, self.input_size + size)
            self.input_size += size

        self._configure_encoders(model, offsets)
        self.policy_inputs = nn.ModuleList(copy.deepcopy(model.history_selectors[group]) for group in model.obs_groups)
        self.policy_slices = [offsets[group] for group in model.obs_groups]
        self.estimator_slices = []
        estimators = []
        for module in model.get_auxiliary_networks().values():
            self.estimator_slices.append(offsets[module.input_group])
            estimators.append(copy.deepcopy(nn.Sequential(module.history_selector, module.estimator)))
        self.estimators = nn.ModuleList(estimators)

    def _configure_encoders(self, model, offsets):
        self.encoder_names = list(model.encoders)
        self.input_shapes = copy.deepcopy(model.input_shapes)
        self.encoder_slices = {name: offsets[cfg["obs_group"]] for name, cfg in model.input_configs.items()}

        # TorchScript resolves module calls statically. Separate the two signatures
        # for export, then restore configuration order before concatenating features.
        self.encoders = nn.ModuleDict()
        self.conditioned_encoders = nn.ModuleDict()
        for name, encoder in model.encoders.items():
            target = self.conditioned_encoders if isinstance(encoder, AMEEncoder) else self.encoders
            target[name] = copy.deepcopy(encoder)

    def _encode_observations(self, obs: torch.Tensor, proprioception: torch.Tensor) -> list[torch.Tensor]:
        features: dict[str, torch.Tensor] = {}
        for name, encoder in self.encoders.items():
            start, end = self.encoder_slices[name]
            inputs = obs[:, start:end].reshape([-1] + self.input_shapes[name])
            features[name] = encoder(inputs)
        for name, encoder in self.conditioned_encoders.items():
            start, end = self.encoder_slices[name]
            inputs = obs[:, start:end].reshape([-1] + self.input_shapes[name])
            features[name] = encoder(inputs, proprioception)
        return [features[name] for name in self.encoder_names]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Reproduce the actor input using observable predictions only.
        # Iterate ModuleLists directly so TorchScript can resolve each module;
        # use the same index to retrieve its slice of the packed observations.
        policy_inputs = []
        for index, selector in enumerate(self.policy_inputs):
            start, end = self.policy_slices[index]
            policy_inputs.append(selector(obs[:, start:end]))
        policy_obs = torch.cat(policy_inputs, dim=-1)
        actor_features = self.obs_normalizer(policy_obs)
        parts = [actor_features]
        parts.extend(self._encode_observations(obs, actor_features))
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
