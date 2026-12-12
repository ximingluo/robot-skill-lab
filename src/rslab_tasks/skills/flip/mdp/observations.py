# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for flip tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..flip_env import FlipEnv


def flip_progress(env: FlipEnv) -> torch.Tensor:
    """Accumulated rotation in radians, takeoff flag, and landing flag. Shape is (num_envs, 3)."""
    return torch.stack((env.rotation_angle, env.has_taken_off, env.has_landed.float()), dim=-1)


def assistance_state(env: FlipEnv) -> torch.Tensor:
    """Assistance probability and outcome. Shape is (num_envs, 1).

    * While assistance is pending, return the configured probability.
    * Before assistance is applied, return zero if the previous episode succeeded, the draw failed,
      the curriculum ended, or assistance is disabled.
    * Once assistance is applied, return one until the episode resets, including after takeoff.
    """
    assistance = env.cfg.events.assist_flip
    # Play mode disables assistance by setting the event to None.
    if assistance is not None and env.common_step_counter < assistance.params["iteration"] * 24:
        probability = assistance.params["probability"]
    else:
        probability = 0.0
    pending = ~env.previous_flip_succeeded & ~env.assistance_attempted
    return torch.where(env.assistance_step >= 0, 1.0, pending.float() * probability).unsqueeze(-1)
