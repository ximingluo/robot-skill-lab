# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

from __future__ import annotations

import statistics
import time
from collections import deque

import torch


class Logger:
    """Aggregate real environment statistics and format the training log."""

    def __init__(
        self,
        run_name: str | None,
        num_envs: int,
        max_episode_length: int,
        device: str,
    ) -> None:
        self.run_name = run_name
        self.num_envs = num_envs
        self.max_episode_length = max_episode_length
        self.device = device

        self.total_timesteps = 0
        self.total_time = 0.0

        # Create buffers
        self.ep_extras = []
        self.rewbuffer = deque(maxlen=100)
        self.lenbuffer = deque(maxlen=100)
        self.cur_reward_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.cur_episode_length = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

    def process_env_step(
        self,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        extras: dict[str, dict[str, float | torch.Tensor]],
    ) -> None:
        """Add metrics from the environment step to the buffers."""
        if "episode" in extras:
            self.ep_extras.append(extras["episode"])
        elif "log" in extras:
            self.ep_extras.append(extras["log"])

        self.cur_reward_sum += rewards
        self.cur_episode_length += 1

        flush_mask = terminated | (self.cur_episode_length >= self.max_episode_length)
        new_ids = flush_mask.nonzero(as_tuple=False)
        if len(new_ids) > 0:
            self.rewbuffer.extend(self.cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
            self.lenbuffer.extend(self.cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
            self.cur_reward_sum[new_ids] = 0
            self.cur_episode_length[new_ids] = 0

    def _episode_extras(self) -> dict[str, float]:
        """Mean of each episode extra over the episodes since the last log."""
        means = {}
        all_keys = dict.fromkeys(k for extra in self.ep_extras for k in extra)
        for key in all_keys:
            metric_values = torch.tensor([], device=self.device)
            for episode_info in self.ep_extras:
                if key not in episode_info:
                    continue
                value = episode_info[key]
                if not isinstance(value, torch.Tensor):
                    value = torch.tensor([value], device=self.device)
                else:
                    value = value.to(self.device).reshape(-1)

                if value.ndim == 0:
                    value = value.unsqueeze(0)
                metric_values = torch.cat((metric_values, value))

            if len(metric_values) > 0:
                means[key] = torch.mean(metric_values).item()
        return means

    def _build_console_log(
        self,
        iteration: int,
        total_iterations: int,
        fps: int,
        collect_time: float,
        wm_learn_time: float,
        policy_learn_time: float,
        losses: dict[str, float],
        extras: dict[str, float],
        iteration_time: float,
        width: int,
        pad: int,
    ) -> str:
        """Build the formatted console log string."""
        log_string = f"""{"#" * width}\n"""
        log_string += f"""\033[1m{f" Learning iteration {iteration}/{total_iterations} ".center(width)}\033[0m \n\n"""

        log_string += f"""{"Run name:":>{pad}} {self.run_name}\n"""

        log_string += (
            f"""{"Total steps:":>{pad}} {self.total_timesteps} \n"""
            f"""{"Steps per second:":>{pad}} {fps:.0f} \n"""
            f"""{"Collection time:":>{pad}} {collect_time:.3f}s \n"""
            f"""{"WM Learning time:":>{pad}} {wm_learn_time:.3f}s \n"""
            f"""{"Policy Learning time:":>{pad}} {policy_learn_time:.3f}s \n"""
        )

        for key, value in losses.items():
            log_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""

        if len(self.rewbuffer) > 0:
            log_string += f"""{"Mean reward:":>{pad}} {statistics.mean(self.rewbuffer):.2f}\n"""
            log_string += f"""{"Mean episode length:":>{pad}} {statistics.mean(self.lenbuffer):.2f}\n"""

        for key, value in extras.items():
            label = f"{key}:" if "/" in key else f"Episode {key}:"
            log_string += f"""{label:>{pad}} {value:.4f}\n"""

        completed_iterations = iteration + 1
        remaining_iterations = total_iterations - completed_iterations
        eta = self.total_time / completed_iterations * remaining_iterations if completed_iterations > 0 else 0.0
        log_string += (
            f"""{"-" * width}\n"""
            f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s\n"""
            f"""{"Time elapsed:":>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.total_time))}\n"""
            f"""{"ETA:":>{pad}} {time.strftime("%H:%M:%S", time.gmtime(eta))}\n"""
        )

        return log_string

    def log(
        self,
        iteration: int,
        total_iterations: int,
        collect_time: float,
        wm_learn_time: float,
        policy_learn_time: float,
        loss_dict: dict[str, float | torch.Tensor],
        num_collected_steps: int,
        width: int = 80,
        pad: int = 40,
    ) -> dict[str, float]:
        """Print the console summary and return the same metrics for experiment tracking."""
        iteration_time = collect_time + wm_learn_time + policy_learn_time
        self.total_timesteps += num_collected_steps
        self.total_time += iteration_time
        fps = int(num_collected_steps / (iteration_time + 1e-6))

        extras = self._episode_extras()
        # Device stats reach the host in one transfer.
        on_device = [k for k, v in loss_dict.items() if isinstance(v, torch.Tensor)]
        values = torch.stack([loss_dict[k] for k in on_device]).tolist() if on_device else []
        losses = {**loss_dict, **dict(zip(on_device, values, strict=True))}
        row = losses | {
            "Perf/total_fps": fps,
            "Perf/collection_time": collect_time,
            "Perf/wm_learning_time": wm_learn_time,
            "Perf/policy_learning_time": policy_learn_time,
        }
        if len(self.rewbuffer) > 0:
            row["Train/mean_reward"] = statistics.mean(self.rewbuffer)
            row["Train/mean_episode_length"] = statistics.mean(self.lenbuffer)
        row |= {k if "/" in k else f"Episode/{k}": v for k, v in extras.items()}
        print(
            self._build_console_log(
                iteration,
                total_iterations,
                fps,
                collect_time,
                wm_learn_time,
                policy_learn_time,
                losses,
                extras,
                iteration_time,
                width,
                pad,
            )
        )
        self.ep_extras.clear()
        return row
