# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CSE, RMA, and CTS auxiliary network configurations."""

from isaaclab.utils import configclass


@configclass
class CSECfg:
    enabled: bool = False
    activation: str = "elu"
    input_group: str = "policy"
    history_length: int = 5
    target_group: str = "estimator_targets"
    hidden_dims: list[int] = [256, 128]
    obs_normalization: bool = True
    learning_rate: float = 1e-3
    num_epochs: int = 1


@configclass
class RMACfg:
    enabled: bool = False
    activation: str = "elu"
    input_group: str = "policy"
    history_length: int = 25
    privileged_groups: list[str] = ["rma_obs"]
    latent_dim: int = 8
    encoder_hidden_dims: list[int] = [256, 128]
    # Teacher normalization; the TCN student always uses L2-normalized latents.
    normalize_latent: bool = True
    learning_rate: float = 1e-3
    num_epochs: int = 1
    # Teacher-only PPO updates. Remaining runner iterations train only the adapter
    # on fresh rollouts, with the policy, teacher, and normalization statistics fixed.
    teacher_iterations: int = 1500


@configclass
class CTSCfg:
    enabled: bool = False
    activation: str = "elu"
    input_group: str = "policy"
    history_length: int = 5
    privileged_groups: list[str] = ["critic", "cts_obs"]
    latent_dim: int = 32
    encoder_hidden_dims: list[int] = [512, 256]
    estimator_hidden_dims: list[int] = [512, 256]
    normalize_latent: bool = True
    learning_rate: float = 1e-3
    num_epochs: int = 5
    teacher_fraction: float = 0.75
