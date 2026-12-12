# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run short Newton rollouts for registered tasks."""

import gymnasium as gym
import pytest
import torch

from isaaclab_tasks.utils import load_cfg_from_registry
from isaaclab_tasks.utils.hydra import resolve_presets

import rslab_tasks  # noqa: F401
from rslab.assets import RSLAB_ASSETS_DIR


def _check_observations(obs, num_envs, step):
    """Check the batch size and numerical validity of all observation groups.

    Require at least one group and one observation per parallel environment in each
    group. Report NaN or Inf values by group and step, with step zero denoting reset.
    """
    assert obs
    for name, value in obs.items():
        assert value.shape[0] == num_envs, name
        assert torch.isfinite(value).all(), f"Non-finite {name} observation at step {step}"


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton MJWarp requires CUDA")
@pytest.mark.parametrize("task_id", sorted(name for name in gym.registry if name.startswith("RobotSkillLab-")))
def test_environment(task_id):
    """Verify that a registered task can reset and step under Newton MJWarp on CUDA.

    Run two parallel environments for 20 steps with random actions to expose invalid scene
    references, batch shape errors, and early numerical instability. Check that
    observations and rewards remain finite and that each environment returns one
    reward and boolean termination and truncation flags per step.

    This smoke test exercises the simulation interface without training or evaluating a policy.
    """
    # Load the unresolved config so we can select MJWarp even when a task defaults to PhysX.
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    cfg = resolve_presets(cfg, selected=("newton_mjwarp",))
    cfg.sim.device = "cuda:0"
    cfg.scene.num_envs = 2
    cfg.seed = 42
    if "supermimic_cfg_entry_point" in gym.spec(task_id).kwargs:
        # SuperMimic normally receives the motion path through --motion_file.
        cfg.commands.motion.motion_file = str(RSLAB_ASSETS_DIR / "data/g1/database/lafan_run1_subject5")

    with gym.make(task_id, cfg=cfg) as env, torch.inference_mode():
        obs, _ = env.reset()
        _check_observations(obs, cfg.scene.num_envs, step=0)
        for step in range(1, 21):
            actions = torch.empty(env.action_space.shape, device=cfg.sim.device).uniform_(-1, 1)
            obs, reward, terminated, truncated, _ = env.step(actions)
            _check_observations(obs, cfg.scene.num_envs, step)
            assert reward.shape == terminated.shape == truncated.shape == (cfg.scene.num_envs,)
            assert torch.isfinite(reward).all(), f"Non-finite reward at step {step}"
            assert terminated.dtype == truncated.dtype == torch.bool
