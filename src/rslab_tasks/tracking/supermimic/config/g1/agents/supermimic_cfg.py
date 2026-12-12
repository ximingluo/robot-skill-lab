# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 presets for the independent SuperMimic training runner."""

from isaaclab.utils import configclass

from rslab_mimic.supermimic.runners.supermimic_runner import SuperMimicRunnerCfg


@configclass
class G1SuperMimicRunnerCfg(SuperMimicRunnerCfg):
    experiment_name: str = "g1"
    representation: str = "gencoord"
    actor_obs: str = "proprio"


@configclass
class G1SuperMimicMaxCoordRunnerCfg(G1SuperMimicRunnerCfg):
    representation: str = "maxcoord"
