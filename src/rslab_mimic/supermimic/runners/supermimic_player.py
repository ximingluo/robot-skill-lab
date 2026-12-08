# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Policy inference and observation history for registered SuperMimic tasks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from rslab_mimic.supermimic.models.task_spec import build_actor_obs_td
from rslab_mimic.supermimic.runners.supermimic_runner import build_actor, build_world_model, load_runner_cfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class SuperMimicPlayer:
    """Run a trained encoder using reference goals or its raw command interface."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        checkpoint: Path,
        encoder: str,
        goal: list[float] | None = None,
    ) -> None:
        self.env = env
        self.cfg = load_runner_cfg(checkpoint / "runner_cfg.json")
        self.wm = build_world_model(self.cfg, env, env.device)
        self.actor = build_actor(self.cfg, self.wm, env.device)
        self.actor.load_state_dict(torch.load(checkpoint / "actor.pt", map_location=env.device, weights_only=True))
        self.actor.eval()
        self.task_spec = next(spec for spec in self.actor.task_specs if spec.name == encoder)
        self.actor.set_slot_mix({spec.name: float(spec.name == encoder) for spec in self.actor.task_specs})
        self.command = env.command_manager.get_term("motion")
        self.goal = None
        if goal is not None:
            raw_goal = torch.tensor(goal, device=env.device).expand(env.num_envs, -1)
            self.goal = self.task_spec.build_inference_goal_obs(raw_goal)

    def _sensor(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        representation = self.wm.representation
        rep = representation.represent(obs["full_state"])
        return representation.compute_actor_sensor(rep, obs["domain_params"], sim_actor_obs=obs["actor"], noisy=False)

    @torch.inference_mode()
    def run(self, steps: int) -> None:
        """Step the physical environment and reset observation history on episode boundaries."""
        obs, _ = self.env.reset()
        history = self._sensor(obs)[:, None].repeat(1, self.cfg.history_length, 1)
        for _ in range(steps):
            goal = self.goal
            if goal is None:
                aux = self.wm.representation.extract_aux_state(obs["full_state"])
                goal = self.task_spec.extract_training_goal(self.command.motion, self.command.time_steps, aux)
            action = self.actor(build_actor_obs_td({self.task_spec.name: goal}, history))
            obs, _, terminated, truncated, _ = self.env.step(action)
            sensor = self._sensor(obs)
            history = torch.cat([history[:, 1:], sensor[:, None]], dim=1)
            history = torch.where((terminated | truncated)[:, None, None], sensor[:, None], history)
