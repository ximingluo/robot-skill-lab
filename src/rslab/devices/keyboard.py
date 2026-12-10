# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keyboard input for planar locomotion."""

from collections.abc import Set


def velocity_input(pressed_keys: Set[str]) -> tuple[float, float, float]:
    """Return forward, leftward and counterclockwise inputs for the currently held keys."""
    return (
        float(("i" in pressed_keys) - ("k" in pressed_keys)),
        float(("j" in pressed_keys) - ("l" in pressed_keys)),
        float(("u" in pressed_keys) - ("o" in pressed_keys)),
    )
