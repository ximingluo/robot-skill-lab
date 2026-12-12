# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged jump observations."""

import torch


def jump_progress(env):
    """Takeoff, landing, peak height, and remaining XY displacement."""
    remaining = env.command_manager.get_term("jump").target_pos_w - env.scene["robot"].data.root_pos_w.torch[:, :2]
    return torch.cat(
        (env.has_taken_off[:, None], env.has_landed[:, None].float(), env.peak_height[:, None], remaining), dim=-1
    )


def assistance_state(env):
    """Return whether assistance was applied this episode. Shape is (num_envs, 1)."""
    return (env.assistance_step >= 0).float().unsqueeze(-1)
