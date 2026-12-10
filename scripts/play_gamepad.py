# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play an RSL-RL velocity policy using a gamepad or the Newton window keyboard."""

import argparse
import contextlib
import logging
import pathlib
import re

import glfw
import gymnasium as gym

from isaaclab_rl.entrypoints.backends import play_rsl_rl

from isaaclab_tasks import utils as task_utils

import rslab.tasks  # noqa: F401  -- register project tasks with Gym


def main() -> None:
    """Configure the velocity task and run interactive playback."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--task")
    parser.add_argument("--checkpoint")
    args, play_args = parser.parse_known_args()

    if args.task:
        from isaaclab.managers import EventTermCfg

        from rslab.envs.mdp import commands
        from rslab.visualizers.newton import camera

        env_spec = gym.spec(args.task)
        env_cfg = task_utils.load_cfg_from_registry(args.task, "env_cfg_entry_point")

        def gamepad_env_cfg():
            cfg = env_cfg.copy()
            cfg.commands.base_velocity.class_type = commands.GamepadVelocityCommand
            cfg.terminations = {}
            # One global interval of zero updates the shared camera once per control step.
            cfg.events.follow_robot_camera = EventTermCfg(
                func=camera.FollowRobotCamera, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True
            )
            return cfg

        play_args.extend(["--task", args.task])

    if args.checkpoint:
        checkpoint_path = pathlib.Path(args.checkpoint)
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path.resolve()
            # The resolver matches run names as regexes; select this exact directory.
            args.checkpoint = task_utils.get_checkpoint_path(
                str(checkpoint_path.parent), re.escape(checkpoint_path.name) + "$", r"model_\d+\.pt$"
            )
        play_args.extend(["--checkpoint", args.checkpoint])
    logging.basicConfig(format="%(message)s")
    logging.getLogger("rslab.devices.gamepad").setLevel(logging.INFO)

    with contextlib.ExitStack() as cleanup:
        if args.task:
            # RSL-RL loads the config by task ID. Swap its factory for the duration of playback.
            cleanup.callback(env_spec.kwargs.update, env_cfg_entry_point=env_spec.kwargs["env_cfg_entry_point"])
            env_spec.kwargs["env_cfg_entry_point"] = gamepad_env_cfg
        # The backend can print help without a display or an input device.
        if "--help" not in play_args and "-h" not in play_args:
            if not glfw.init():
                raise RuntimeError("Could not initialize GLFW. Start gamepad play from a desktop session.")
            cleanup.callback(glfw.terminate)
        play_rsl_rl.run(["--num_envs", "1", "--viz", "newton", "--real-time", *play_args])


if __name__ == "__main__":
    main()
