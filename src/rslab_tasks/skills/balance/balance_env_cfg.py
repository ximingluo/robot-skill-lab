# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for balance state tracking."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from rslab.envs.skills_env_cfg import SkillsEnvCfg


@configclass
class BalanceEnvCfg(SkillsEnvCfg):
    """Configuration for balance state and scene entity selection."""

    feet_body_names: list[str] = MISSING
    """Ordered foot body names shared by the robot and contact sensor."""
