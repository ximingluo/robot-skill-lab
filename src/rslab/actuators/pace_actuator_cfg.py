# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

from __future__ import annotations

from isaaclab.actuators import DCMotorCfg
from isaaclab.utils.configclass import configclass

from .pace_actuator import PaceDCMotor


@configclass
class PaceDCMotorCfg(DCMotorCfg):
    """Configuration for a DC motor with delayed commands."""

    class_type: type = PaceDCMotor
    """The associated actuator class: :class:`PaceDCMotor`."""

    max_delay_step: int = 1
    """Maximum command delay in physics steps. Defaults to 1.

    Each environment samples an integer delay from 1 to this value at initialization
    and every reset. The delay stays fixed until resampled. A value of 0 disables it.
    Each step lasts ``sim.dt`` seconds (5 ms when ``sim.dt = 0.005``).
    """
