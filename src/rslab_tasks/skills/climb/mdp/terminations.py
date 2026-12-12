# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pit task failure conditions."""


def base_flipped(env):
    """Terminate when the base is substantially upside down, allowing normal climbing pitch."""
    return env.scene["robot"].data.projected_gravity_b.torch[:, 2] > 0.5
