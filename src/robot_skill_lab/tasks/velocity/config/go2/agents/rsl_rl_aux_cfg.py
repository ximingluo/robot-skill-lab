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
    hidden_dims: list[int] = [128, 64]
    learning_rate: float = 1e-3
    num_epochs: int = 1


@configclass
class RMACfg:
    enabled: bool = False
    activation: str = "elu"
    input_group: str = "policy"
    history_length: int = 8
    privileged_group: str = "critic"
    latent_dim: int = 16
    encoder_hidden_dims: list[int] = [128, 64]
    # Teacher normalization; the TCN student always uses L2-normalized latents.
    normalize_latent: bool = True
    learning_rate: float = 1e-3
    num_epochs: int = 1
    # Both encoders learn from iteration zero. After this many PPO updates,
    # the policy uses student latents and continues PPO; the teacher is fixed.
    teacher_iterations: int = 500


@configclass
class CTSCfg:
    enabled: bool = False
    activation: str = "elu"
    input_group: str = "policy"
    history_length: int = 5
    privileged_group: str = "critic"
    latent_dim: int = 32
    encoder_hidden_dims: list[int] = [128, 64]
    estimator_hidden_dims: list[int] = [128, 64]
    normalize_latent: bool = True
    learning_rate: float = 1e-3
    num_epochs: int = 1
    teacher_fraction: float = 0.75
