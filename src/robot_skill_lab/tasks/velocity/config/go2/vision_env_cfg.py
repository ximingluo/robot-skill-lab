# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 rough-terrain locomotion with a ground-truth elevation map."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ... import mdp
from ...velocity_env_cfg import EstimationObservationsCfg
from .rough_env_cfg import UnitreeGo2RoughEnvCfg


@configclass
class VisionObservationsCfg(EstimationObservationsCfg):
    @configclass
    class TerrainCfg(ObsGroup):
        terrain_map = ObsTerm(func=mdp.TerrainMap, params={"sensor_cfg": SceneEntityCfg("height_scanner")})

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False
            self.history_length = 0

    terrain: TerrainCfg = TerrainCfg()


@configclass
class UnitreeGo2VisionEnvCfg(UnitreeGo2RoughEnvCfg):
    """Reuse Rough dynamics and rewards; expose the existing scan as a spatial map.

    Map extent and resolution remain controlled by scene.height_scanner.pattern_cfg.
    Its default 1.6 x 1.0 m grid at 0.1 m spacing yields [11, 17, 3] XYZ points in the base-yaw frame.
    """

    observations: VisionObservationsCfg = VisionObservationsCfg()
