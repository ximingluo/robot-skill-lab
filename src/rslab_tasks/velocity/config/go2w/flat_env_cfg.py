# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Go2W velocity-tracking environment on flat terrain."""

from isaaclab.utils import configclass

from .rough_env_cfg import Go2WRoughEnvCfg


@configclass
class Go2WFlatEnvCfg(Go2WRoughEnvCfg):
    """Configuration for the Go2W velocity-tracking environment on flat terrain."""

    def __post_init__(self):
        super().__post_init__()

        # physics
        newton_mjwarp = self.sim.physics.newton_mjwarp
        newton_mjwarp.solver_cfg.njmax = 65
        newton_mjwarp.solver_cfg.nconmax = 35
        self.sim.physics.default = newton_mjwarp
        # scene
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        # observations
        self.observations.policy.history_length = None
        self.observations.critic.height_scan = None
        self.observations.estimator_targets = None
        self.observations.rma_obs = None
        self.observations.cts_obs = None
        # rewards
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.feet_air_time.weight = 0.0
        # curriculum
        self.curriculum.terrain_levels = None
