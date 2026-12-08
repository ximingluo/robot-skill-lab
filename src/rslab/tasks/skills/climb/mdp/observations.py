# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged pit state."""

import torch


def climb_progress(env):
    """Four wheel lift scores, success, assistance, and pit depth."""
    return torch.cat(
        (
            env.wheel_progress,
            env.succeeded[:, None].float(),
            (env.assistance_step >= 0)[:, None].float(),
            -env.scene.env_origins[:, 2:3],
        ),
        dim=-1,
    )
