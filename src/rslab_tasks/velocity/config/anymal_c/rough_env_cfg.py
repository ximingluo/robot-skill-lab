# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from isaaclab.utils import configclass, replace

from rslab_tasks.velocity.velocity_env_cfg import AsymmetricObservationsCfg, LocomotionVelocityRoughEnvCfg

##
# Pre-defined configs
##
from rslab.assets.robots.anymal import ANYMAL_C_CFG  # isort: skip


@configclass
class AnymalCRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    observations: AsymmetricObservationsCfg = AsymmetricObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # scene
        self.scene.robot = replace(ANYMAL_C_CFG, prim_path="{ENV_REGEX_NS}/Robot")
