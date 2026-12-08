# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Environment action parameters shared by training and export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def extract_action_scale_offset(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract action scale and default offset from an env's action manager.

    Returns 1-D tensors (squeezed to a single row if batched).
    """
    action_manager = env.unwrapped.action_manager
    action_term = action_manager.get_term(action_manager.active_terms[0])
    return action_term._scale[0].clone(), action_term._offset[0].clone()
