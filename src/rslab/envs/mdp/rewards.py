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


class pace_energy(ManagerTermBase):
    """Compute the velocity-normalized power cost proposed in PACE.

    Use a negative reward weight. The cost combines motor copper losses, net mechanical power
    and the work done by gravity. During ascent, energy stored as gravitational potential energy
    reduces the cost. At reset, Metrics/pace_power_w reports the mean episode power in watts
    before command normalization and reward weighting.

    The normalized cost is computed as follows::

        P_copper = Σ_j c_j τ_j²
        P_net = Σ_j τ_j ω_j
        P_mech = max(P_net, 0) + η min(P_net, 0)
        P_gravity = g_z Σ_b m_b v_b,z
        cost = (P_copper + P_mech + P_gravity) / (1 + ‖v_cmd,xy‖²)

    Here τ_j and ω_j are the applied torque and velocity of joint j, c_j is its copper loss coefficient,
    and η is the regeneration efficiency. Each body b has mass m_b and vertical center-of-mass velocity
    v_b,z. Gravity g_z is negative in a z-up world, and v_cmd,xy is the commanded planar velocity.

    Reference:
        https://arxiv.org/pdf/2509.06342#page=9 (Eqs. 11–16)

    Args:
        env: The simulation environment.
        copper_loss_coeff: Copper loss coefficient R / (r * k_t)² in W/(N·m)². Provide a scalar
            or a tensor in articulation joint order on the simulation device.
        regen_efficiency: Fraction of negative net mechanical power recovered by the drives, in [0, 1].
        command_name: Name of the velocity command.
        asset_cfg: Scene entity identifying the robot. All joints and bodies contribute to the cost.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._power_sum = torch.zeros(self.num_envs, device=self.device)
        self._sample_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Log mean power for the completed episodes and clear only their samples."""
        if env_ids is None:
            env_ids = slice(None)

        # The runner can randomize episode lengths, so count actual power samples.
        if self.cfg.weight != 0.0:
            mean_power = self._power_sum[env_ids] / self._sample_count[env_ids].clamp_min(1)
            self._env.extras["log"]["Metrics/pace_power_w"] = mean_power.mean()
        self._power_sum[env_ids] = 0.0
        self._sample_count[env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        copper_loss_coeff: float | torch.Tensor,
        regen_efficiency: float,
        command_name: str = "base_velocity",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        joint_torque = asset.data.applied_torque.torch
        joint_vel = asset.data.joint_vel.torch

        # Electrical power dissipated in the motor windings.
        copper_loss = torch.sum(copper_loss_coeff * joint_torque.square(), dim=1)
        # Apply regeneration only after summing signed power across all joints.
        mechanical_power = torch.sum(joint_torque * joint_vel, dim=1)
        mechanical_power = torch.where(mechanical_power < 0.0, regen_efficiency * mechanical_power, mechanical_power)
        # In a z-up world, gravity does negative work during ascent.
        body_mass = asset.data.body_mass.torch
        body_com_vel_z = asset.data.body_com_lin_vel_w.torch[..., 2]
        gravity_power = env.cfg.sim.gravity[2] * torch.sum(body_mass * body_com_vel_z, dim=1)
        power = copper_loss + mechanical_power + gravity_power

        self._power_sum.add_(power)
        self._sample_count.add_(1)

        # Normalize by commanded planar speed, excluding the yaw rate.
        commanded_vel_xy = env.command_manager.get_command(command_name)[:, :2]
        speed_squared = torch.sum(commanded_vel_xy.square(), dim=1)
        return power / (1.0 + speed_squared)
