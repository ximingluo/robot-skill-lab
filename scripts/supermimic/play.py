# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a SuperMimic checkpoint using the registered task's native play mode."""

import argparse
import json
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config

import rslab_tasks  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Directory containing actor.pt and runner_cfg.json."
    )
    parser.add_argument("--motion_file")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder", default="motion", help="Encoder name from the checkpoint's task specs.")
    parser.add_argument(
        "--goal", type=json.loads, help="Raw encoder command as a JSON array; omit for reference goals."
    )
    add_launcher_args(parser)
    args, overrides = parser.parse_known_args()
    task = json.loads((args.checkpoint / "task.json").read_text())
    env_cfg, _ = resolve_task_config(task["task"], None, play_mode=True, overrides=overrides)
    env_cfg.commands.motion.motion_file = args.motion_file or task["motion_file"]
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    with launch_simulation(env_cfg, args):
        import gymnasium as gym

        from isaaclab.utils.seed import configure_seed

        from rslab_mimic.supermimic.runners.supermimic_player import SuperMimicPlayer

        configure_seed(args.seed)
        env = gym.make(task["task"], cfg=env_cfg).unwrapped
        try:
            SuperMimicPlayer(env, args.checkpoint, args.encoder, args.goal).run(args.steps)
        finally:
            env.close()


if __name__ == "__main__":
    main()
