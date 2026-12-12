# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for flip environments."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from rslab.envs.skills_env_cfg import SkillsEnvCfg


@configclass
class FlipEnvCfg(SkillsEnvCfg):
    """Skill environment configuration with foot selection and takeoff detection."""

    feet_body_names: list[str] = MISSING
    """Ordered foot body names shared by the robot and contact sensor."""

    success_angle_threshold: float = 0.25
    """Maximum rotation error for a successful landing, in radians."""
