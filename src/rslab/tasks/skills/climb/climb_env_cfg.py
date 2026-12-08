# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for wheel support and pit geometry."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from rslab.envs.skills_env_cfg import SkillsEnvCfg


@configclass
class ClimbEnvCfg(SkillsEnvCfg):
    """Configuration for climb state and scene entity selection."""

    feet_body_names: list[str] = MISSING
    """Ordered foot body names shared by the robot and contact sensor."""

    foot_scanners: tuple[str, ...] = MISSING
    """Terrain scanners ordered to match the wheel bodies."""

    wheel_radius: float = MISSING
    """Wheel radius in meters, used to compute wheel-bottom height."""
