# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convolutional encoding of spatial observations."""

import math

import torch
from rsl_rl.utils import resolve_nn_activation
from torch import nn


class CNNEncoder(nn.Module):
    """Encode channel-last spatial observations into a fixed-size feature vector."""

    def __init__(self, input_shape, output_dim, channels=(16, 32), kernel_size=5, activation="elu"):
        super().__init__()
        height, width, input_channels = input_shape
        layers = []
        for output_channels in channels:
            layers.extend(
                [
                    nn.Conv2d(input_channels, output_channels, kernel_size, padding="same"),
                    resolve_nn_activation(activation),
                ]
            )
            input_channels = output_channels
        self.features = nn.Sequential(*layers)
        self.projection = nn.Linear(math.prod((height, width, input_channels)), output_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs.permute(0, 3, 1, 2))
        return self.projection(features.flatten(1))
