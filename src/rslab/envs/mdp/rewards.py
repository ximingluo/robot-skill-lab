# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms shared by robot environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import RewardTermCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


class joint_acc_l2(ManagerTermBase):
    """Penalize joint accelerations on the articulation using L2 squared kernel.

    The joint accelerations are computed from velocities at consecutive environment steps. This keeps the
    finite-difference interval equal to the environment step interval for every actuator implementation.

    .. note::
        Only the joints configured in :attr:`asset_cfg.joint_ids` will have their joint accelerations
        contribute to the term.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # store the asset and initialize the joint velocity history
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._joint_ids = asset_cfg.joint_ids
        self._previous_joint_vel = self._asset.data.joint_vel.torch[:, self._joint_ids].clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        # synchronize the velocity history with the reset state
        self._previous_joint_vel[env_ids] = self._asset.data.joint_vel.torch[:, self._joint_ids][env_ids]

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        # compute the acceleration over one environment step
        joint_vel = self._asset.data.joint_vel.torch[:, self._joint_ids]
        joint_acc = (joint_vel - self._previous_joint_vel) / env.step_dt
        # update the velocity history for the next environment step
        self._previous_joint_vel.copy_(joint_vel)
        return torch.sum(torch.square(joint_acc), dim=1)
