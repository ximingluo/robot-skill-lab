# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Domain randomization for the native Newton SuperMimic task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from newton import ModelFlags

from isaaclab.utils.math import sample_uniform
from isaaclab_newton.envs.mdp.events import randomize_rigid_body_material

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg, SceneEntityCfg


class randomize_domain_parameters(randomize_rigid_body_material):
    """Apply and record shared foot friction, torso COM offset and encoder bias.

    The conditioning layout is [friction, com_x, com_y, com_z, encoder_bias...].
    Values are normalized to [-1, 1] with the configured uniform distributions.
    Only dynamics and critic receive this vector. The actor receives biased sensors.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._torso_ids = self.asset.find_bodies(cfg.params["com_body_name"])[0]
        self._default_com = self.asset.data.body_com_pose_b.torch[:, self._torso_ids].clone()

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        static_friction_range: tuple[float, float],
        dynamic_friction_range: tuple[float, float],
        restitution_range: tuple[float, float],
        num_buckets: int,
        com_body_name: str,
        com_range: tuple[float, float, float],
        encoder_bias_range: tuple[float, float],
    ) -> None:
        command = env.command_manager.get_term("motion")
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        friction = sample_uniform(*static_friction_range, (len(ids), 1), device=env.device)
        friction_view = wp.to_torch(self._friction_binding)
        friction_view[ids[:, None], self._shape_indices.to(env.device)] = friction
        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

        com_scale = torch.tensor(com_range, device=env.device)
        com_offset = (2 * torch.rand(len(ids), 3, device=env.device) - 1) * com_scale
        coms = self._default_com[ids].clone()
        coms[..., :3] += com_offset[:, None]
        self.asset.set_coms_index(coms=coms, body_ids=self._torso_ids, env_ids=ids)
        bias = sample_uniform(*encoder_bias_range, (len(ids), self.asset.num_joints), device=env.device)
        command.encoder_bias[ids] = bias
        low, high = static_friction_range
        command.domain_params[ids] = torch.cat(
            [
                (friction - (low + high) / 2) / ((high - low) / 2),
                com_offset / com_scale,
                bias / encoder_bias_range[1],
            ],
            dim=-1,
        )
