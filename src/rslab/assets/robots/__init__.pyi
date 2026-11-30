# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

__all__ = [
    "ANYMAL_C_CFG",
    "ANYDRIVE_3_PACE_ACTUATOR_CFG",
    "UNITREE_GO2_CFG",
    "UNITREE_GO2W_CFG",
    "G1_CFG",
    "G1_MINIMAL_CFG",
]

from .anymal import ANYDRIVE_3_PACE_ACTUATOR_CFG, ANYMAL_C_CFG
from .unitree import G1_CFG, G1_MINIMAL_CFG, UNITREE_GO2_CFG, UNITREE_GO2W_CFG
