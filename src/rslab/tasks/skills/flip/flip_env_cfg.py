# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for flip environments."""

from dataclasses import MISSING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from rslab.envs.skills_env_cfg import SkillsEnvCfg


@configclass
class FlipEnvCfg(SkillsEnvCfg):
    """Skill environment configuration with foot selection and takeoff detection."""

    feet_cfg: SceneEntityCfg = MISSING
    """Contact sensor and foot bodies used to detect takeoff."""

    contact_threshold: float = 1.0
    """Minimum contact force magnitude, in newtons."""
