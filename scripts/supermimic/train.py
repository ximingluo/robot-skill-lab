# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train SuperMimic through Isaac Lab's native launcher and Gym task registry."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config

import rslab_tasks  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--motion_file", required=True)
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--max_iterations", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--logger", choices=["tensorboard", "console", "wandb"], help="Logging backend (default: tensorboard)"
    )
    add_launcher_args(parser)
    args, overrides = parser.parse_known_args()
    env_cfg, runner_cfg = resolve_task_config(args.task, "supermimic_cfg_entry_point", overrides=overrides)
    env_cfg.commands.motion.motion_file = args.motion_file
    env_cfg.commands.motion.sampling_mode = (
        "external" if runner_cfg.sampling_mode == "return" else runner_cfg.sampling_mode
    )
    env_cfg.seed = args.seed
    if args.logger is not None:
        runner_cfg.logger = args.logger
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if args.max_iterations is not None:
        runner_cfg.max_iterations = args.max_iterations
    if args.device is not None:
        env_cfg.sim.device = args.device
    # The launcher and scene populate runtime fields on the live configuration.
    training_env_cfg = env_cfg.copy()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym

        from isaaclab.utils.seed import configure_seed

        from rslab_mimic.supermimic.runners.supermimic_runner import SuperMimicRunner

        configure_seed(args.seed)
        env = gym.make(args.task, cfg=env_cfg).unwrapped
        try:
            SuperMimicRunner(env, runner_cfg, args.task, env_cfg=training_env_cfg, device=env.device).run()
        finally:
            env.close()


if __name__ == "__main__":
    main()
