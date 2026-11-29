# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark trained velocity policies in one shared simulation."""

import argparse
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import torch
import yaml
from rsl_rl.utils import resolve_class

# Select the headless plotting backend before importing pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config

# Register project tasks with Gymnasium.
import robot_skill_lab.tasks  # noqa: F401

# Velocity commands: (vx [m/s], vy [m/s], yaw rate [rad/s]).
VELOCITY_COMMANDS = [
    (0.5, 0.0, 0.0),
    (-0.5, 0.0, 0.0),
    (0.0, 0.25, 0.0),
    (0.0, -0.25, 0.0),
    (0.0, 0.0, 0.5),
    (0.0, 0.0, -0.5),
    (0.5, 0.0, 0.25),
    (0.5, 0.0, -0.25),
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
]

# Metric names and display labels.
METRIC_LABELS = {
    "error_vel_xy": "Linear velocity error [m/s]",
    "error_vel_yaw": "Yaw velocity error [rad/s]",
    "completion_rate": "Completion rate",
    "episode_length_s": "Episode length [s]",
    "reward": "Episode return",
}


class BenchmarkVelocityCommand(UniformVelocityCommand):
    """Assign one fixed velocity command to each terrain-command test case."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Commands vary fastest in the terrain-command Cartesian product.
        command_ids = torch.arange(self.num_envs, device=self.device) % len(VELOCITY_COMMANDS)
        self.velocity_commands = torch.tensor(VELOCITY_COMMANDS, device=self.device)[command_ids]

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids] = self.velocity_commands[env_ids]


def save_results(log_dir, run_names, eval_cases, episode_sums, episode_completed, step_dt, rollout_data):
    """Write per-episode measurements, model averages, and comparison figures."""
    data_dir = log_dir / "data"
    plot_dir = log_dir / "plots"
    data_dir.mkdir()
    plot_dir.mkdir()

    # Prepare results
    episode_stats = episode_sums.cpu().numpy().reshape(len(run_names), len(eval_cases), 4)
    episode_completion = episode_completed.cpu().numpy().reshape(len(run_names), len(eval_cases))
    episode_metrics = {
        "error_vel_xy": episode_stats[:, :, 2] / episode_stats[:, :, 1],
        "error_vel_yaw": episode_stats[:, :, 3] / episode_stats[:, :, 1],
        "completion_rate": episode_completion.astype(float),
        "episode_length_s": episode_stats[:, :, 1] * step_dt,
        "reward": episode_stats[:, :, 0],
    }
    # Export rollout tensors as [policy, environment, time, velocity component].
    trajectory_data = {}
    for key, value in rollout_data.items():
        shape = (value.shape[0], len(run_names), len(eval_cases), *value.shape[2:])
        trajectory_data[key] = value.reshape(shape).movedim(0, 2).cpu().numpy()
    time = np.arange(trajectory_data["valid"].shape[2]) * step_dt

    # Save data
    with (data_dir / "episodes.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "terrain_level", "terrain_column", "command_id", *METRIC_LABELS])
        for policy_id, run_name in enumerate(run_names):
            for env_id, eval_case in enumerate(eval_cases):
                writer.writerow(
                    [run_name, *eval_case, *(episode_metrics[key][policy_id, env_id] for key in METRIC_LABELS)]
                )
    with (data_dir / "summary.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "episodes", *METRIC_LABELS])
        for policy_id, run_name in enumerate(run_names):
            writer.writerow(
                [run_name, len(eval_cases), *(episode_metrics[key][policy_id].mean() for key in METRIC_LABELS)]
            )

    np.savez_compressed(
        data_dir / "trajectories.npz",
        time=time,
        runs=np.asarray(run_names),
        terrain_level=np.asarray([level for level, _, _ in eval_cases]),
        terrain_column=np.asarray([column for _, column, _ in eval_cases]),
        command_id=np.asarray([command_id for _, _, command_id in eval_cases]),
        velocity_commands=np.asarray(VELOCITY_COMMANDS),
        termination_time=episode_metrics["episode_length_s"],
        completed=episode_completion,
        **trajectory_data,
    )

    # Plot comparison
    labels = [name[20:] for name in run_names]
    colors = ["0.5", *[plt.get_cmap("tab10")(i % 10) for i in range(len(run_names) - 1)]]
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, len(run_names) * 0.6)), layout="constrained")
    for ax, key in zip(axes, ("error_vel_xy", "error_vel_yaw"), strict=True):
        mean_errors = episode_metrics[key].mean(axis=1)
        improvement_pct = (mean_errors[0] - mean_errors) / mean_errors[0] * 100.0
        bars = ax.barh(np.arange(len(labels)), mean_errors, color=colors)
        ax.set_yticks(np.arange(len(labels)), labels)
        annotations = [f"{mean_errors[0]:.3f} (baseline)"]
        annotations.extend(
            f"{error:.3f} ({gain:+.1f}%)" for error, gain in zip(mean_errors[1:], improvement_pct[1:], strict=True)
        )
        ax.bar_label(bars, labels=annotations, padding=5)
        ax.invert_yaxis()
        ax.set_xlim(0, mean_errors.max() * 1.6)
        ax.set_xlabel(METRIC_LABELS[key])
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Velocity tracking — lower error is better; positive % means improvement")
    fig.savefig(plot_dir / "comparison.png", dpi=180)
    plt.close(fig)

    # Plot response
    # Forward tracking on terrain level 5, column 0.
    response_env_id = eval_cases.index((5, 0, 0))
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout="constrained")
    command_velocities = np.broadcast_to(VELOCITY_COMMANDS[eval_cases[response_env_id][2]], (len(time), 3))
    for component, (ax, title) in enumerate(zip(axes, ("vx [m/s]", "vy [m/s]", "yaw rate [rad/s]"), strict=True)):
        ax.step(time, command_velocities[:, component], where="post", color="black", linestyle="--", label="Command")
        for policy_id, label in enumerate(labels):
            valid_steps = trajectory_data["valid"][policy_id, response_env_id]
            ax.plot(
                time[valid_steps],
                trajectory_data["actual"][policy_id, response_env_id, valid_steps, component],
                color=colors[policy_id],
                label=label,
            )
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[-1].set_xlabel("Time [s]")
    level, column, command_id = eval_cases[response_env_id]
    fig.suptitle(f"Velocity response — terrain level {level}, column {column}, command {VELOCITY_COMMANDS[command_id]}")
    fig.savefig(plot_dir / "response.png", dpi=180)
    plt.close(fig)


def main():
    """Evaluate policies on matched terrain-command pairs."""
    # Arguments
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="RobotSkillLab-Velocity-Rough-UnitreeGo2")
    parser.add_argument(
        "--runs", nargs="+", required=True, type=Path, help="Relative or absolute paths to training run directories."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--terrain_levels", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    parser.add_argument("--episode_length_s", type=float, default=10.0)
    parser.add_argument("--action_delay_steps", type=int, default=1, help="Maximum action delay in physics steps.")
    add_launcher_args(parser)
    args_cli = parser.parse_args()

    # Configurations
    env_cfg, _ = resolve_task_config(args_cli.task, None, overrides=[])
    run_paths = args_cli.runs
    run_names = [path.name for path in run_paths]
    checkpoint_paths = [max(path.glob("model_*.pt"), key=lambda file: int(file.stem[6:])) for path in run_paths]
    agent_cfgs = [yaml.unsafe_load((path / "params/agent.yaml").read_text()) for path in run_paths]
    log_dir = Path("logs/benchmark") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir.mkdir(parents=True)

    # Evaluation environments
    terrain_cfg = env_cfg.scene.terrain.terrain_generator
    terrain_cfg.num_cols = 10
    terrain_cfg.seed = args_cli.seed
    terrain_cfg.curriculum = True
    eval_cases = list(
        itertools.product(args_cli.terrain_levels, range(terrain_cfg.num_cols), range(len(VELOCITY_COMMANDS)))
    )
    num_envs_per_policy = len(eval_cases)
    env_cfg.scene.num_envs = len(run_paths) * num_envs_per_policy
    env_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = args_cli.episode_length_s
    env_cfg.curriculum.terrain_levels = None

    # Initial states and dynamics
    env_cfg.events.add_base_mass = None
    env_cfg.events.base_com = None
    env_cfg.events.push_robot = None
    env_cfg.events.reset_base.params["pose_range"] = {}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    env_cfg.observations.policy.enable_corruption = False
    for actuator_cfg in env_cfg.scene.robot.actuators.values():
        actuator_cfg.max_delay_step = args_cli.action_delay_steps

    # Velocity commands
    env_cfg.commands.base_velocity = UniformVelocityCommandCfg(
        class_type=BenchmarkVelocityCommand,
        asset_name="robot",
        ranges=env_cfg.commands.base_velocity.ranges,
        heading_command=False,
        rel_standing_envs=0.0,
        resampling_time_range=(args_cli.episode_length_s + 1, args_cli.episode_length_s + 1),
    )
    env_cfg.commands.base_velocity.ranges.heading = None

    # Simulation
    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=None)
        unwrapped_env = env.unwrapped
        terrain = unwrapped_env.scene.terrain
        device = unwrapped_env.device
        # Assign identical terrain-command pairs to each policy.
        terrain.terrain_levels[:] = torch.tensor([level for level, _, _ in eval_cases], device=device).repeat(
            len(run_paths)
        )
        terrain.terrain_types[:] = torch.tensor([column for _, column, _ in eval_cases], device=device).repeat(
            len(run_paths)
        )
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        env.seed(args_cli.seed)
        obs, _ = env.reset()

        # Policies
        policies = []
        policy_env_slices = [
            slice(index * num_envs_per_policy, (index + 1) * num_envs_per_policy) for index in range(len(run_paths))
        ]
        for checkpoint_path, agent_cfg, policy_env_slice in zip(
            checkpoint_paths, agent_cfgs, policy_env_slices, strict=True
        ):
            actor_class, actor_cfg = resolve_class(agent_cfg["actor"])
            policy = actor_class(
                obs[policy_env_slice], agent_cfg["obs_groups"], "actor", env.num_actions, **actor_cfg
            ).to(device)
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            policy.load_state_dict(checkpoint["actor_state_dict"])
            policy.eval()
            policies.append(policy)
            print(f"[INFO] Loaded checkpoint: {checkpoint_path}")

        # Evaluation metadata
        benchmark_cfg = {
            "task": args_cli.task,
            "models": {
                "runs": [str(path.resolve()) for path in run_paths],
                "checkpoints": [str(path.resolve()) for path in checkpoint_paths],
                "baseline_index": 0,
            },
            "evaluation": {
                "seed": args_cli.seed,
                "terrain_levels": args_cli.terrain_levels,
                "terrain_columns": terrain_cfg.num_cols,
                "velocity_commands": VELOCITY_COMMANDS,
                "episode_length_s": env_cfg.episode_length_s,
                "episodes_per_model": num_envs_per_policy,
                "action_delay_steps": args_cli.action_delay_steps,
                "observation_noise": env_cfg.observations.policy.enable_corruption,
            },
        }
        (log_dir / "config.json").write_text(json.dumps(benchmark_cfg, indent=2) + "\n")

        # Rollout
        # Only the first episode in each environment contributes to the metrics.
        active_env_mask = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        episode_completed = torch.zeros_like(active_env_mask)
        episode_sums = torch.zeros(env.num_envs, 4, device=device)
        rollout_data = {
            "target": torch.zeros(unwrapped_env.max_episode_length, env.num_envs, 3, device=device),
            "actual": torch.zeros(unwrapped_env.max_episode_length, env.num_envs, 3, device=device),
            "valid": torch.zeros(unwrapped_env.max_episode_length, env.num_envs, dtype=torch.bool, device=device),
        }
        robot = unwrapped_env.scene["robot"]

        # Collect rollout
        with torch.inference_mode():
            for step_idx in range(unwrapped_env.max_episode_length):
                # Record state
                commands = unwrapped_env.command_manager.get_command("base_velocity")
                rollout_data["target"][step_idx] = commands
                rollout_data["actual"][step_idx, :, :2] = robot.data.root_lin_vel_b.torch[:, :2]
                rollout_data["actual"][step_idx, :, 2] = robot.data.root_ang_vel_b.torch[:, 2]
                rollout_data["valid"][step_idx] = active_env_mask
                tracking_errors = torch.stack(
                    (
                        (commands[:, :2] - robot.data.root_lin_vel_b.torch[:, :2]).norm(dim=-1),
                        (commands[:, 2] - robot.data.root_ang_vel_b.torch[:, 2]).abs(),
                    ),
                    dim=-1,
                )

                # Policy inference
                action_batches = []
                for policy, agent_cfg, policy_env_slice in zip(policies, agent_cfgs, policy_env_slices, strict=True):
                    policy_actions = policy(obs[policy_env_slice])
                    if agent_cfg["clip_actions"] is not None:
                        policy_actions = policy_actions.clamp(-agent_cfg["clip_actions"], agent_cfg["clip_actions"])
                    action_batches.append(policy_actions)

                # Environment step
                obs, rewards, dones, extras = env.step(torch.cat(action_batches))

                # Episode statistics
                episode_sums[active_env_mask, 0] += rewards[active_env_mask]
                episode_sums[active_env_mask, 1] += 1
                episode_sums[active_env_mask, 2:] += tracking_errors[active_env_mask]
                done_env_mask = active_env_mask & dones.bool()
                episode_completed[done_env_mask] = (
                    extras["time_outs"][done_env_mask] & ~unwrapped_env.reset_terminated[done_env_mask]
                )
                active_env_mask &= ~dones.bool()
                for policy, policy_env_slice in zip(policies, policy_env_slices, strict=True):
                    policy.reset(dones[policy_env_slice])
                if not active_env_mask.any():
                    break

        # Results
        save_results(
            log_dir, run_names, eval_cases, episode_sums, episode_completed, unwrapped_env.step_dt, rollout_data
        )
        print(f"[INFO] Benchmark results: {log_dir}")
        env.close()


if __name__ == "__main__":
    main()
