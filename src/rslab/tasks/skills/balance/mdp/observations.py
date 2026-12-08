# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged balance observations."""

import torch


def balance_progress(env):
    """Target pitch, valid support, and continuous holding time."""
    command = env.command_manager.get_term("balance")
    return torch.stack((command.target_pitch, env.is_balanced.float(), env.balance_time), dim=-1)


def assistance_state(env):
    """Return whether assistance was applied this episode. Shape is (num_envs, 1)."""
    return (env.assistance_step >= 0).float().unsqueeze(-1)
