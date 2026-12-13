# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Functions to specify the symmetry in the observation and action space for ANYmal."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# specify the functions that are available for import
__all__ = ["compute_symmetric_states"]


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """Augments the given observations and actions by applying symmetry transformations.

    This function creates augmented versions of the provided observations and actions by applying
    four symmetrical transformations: original, left-right, front-back, and diagonal. The symmetry
    transformations are beneficial for reinforcement learning tasks by providing additional
    diverse data without requiring additional data collection.

    Args:
        env: The environment instance.
        obs: The original observation tensor dictionary. Defaults to None.
        actions: The original actions tensor. Defaults to None.

    Returns:
        Augmented observations and actions tensors, or None if the respective input was None.
    """
    if obs is None and actions is None:
        return None, None

    # resolve the mirrored joints from the robot's joint names (the order depends on the backend)
    joint_names = tuple(env.unwrapped.scene["robot"].joint_names)

    # observations
    if obs is not None:
        batch_size = obs.batch_size[0]
        # Repeat the original batch for the four symmetries, leaving the first copy unchanged.
        obs_aug = obs.repeat(4)

        # policy and critic observation groups
        for group in ("policy", "critic"):
            if group not in obs:
                continue
            terms = tuple(env.unwrapped.observation_manager.active_terms[group])

            # -- left-right
            obs_aug[group][batch_size : 2 * batch_size] = _transform_observations_left_right(
                obs[group], terms, joint_names
            )

            # -- front-back
            obs_aug[group][2 * batch_size : 3 * batch_size] = _transform_observations_front_back(
                obs[group], terms, joint_names
            )

            # -- diagonal
            obs_aug[group][3 * batch_size :] = _transform_observations_front_back(
                obs_aug[group][batch_size : 2 * batch_size], terms, joint_names
            )
    else:
        obs_aug = None

    # actions
    if actions is not None:
        batch_size = actions.shape[0]
        # since we have 4 different symmetries, we need to augment the batch size by 4
        actions_aug = torch.zeros(batch_size * 4, actions.shape[1], device=actions.device)
        # -- original
        actions_aug[:batch_size] = actions[:]
        # -- left-right
        actions_aug[batch_size : 2 * batch_size] = _transform_actions_left_right(actions, joint_names)
        # -- front-back
        actions_aug[2 * batch_size : 3 * batch_size] = _transform_actions_front_back(actions, joint_names)
        # -- diagonal
        actions_aug[3 * batch_size :] = _transform_actions_front_back(
            actions_aug[batch_size : 2 * batch_size], joint_names
        )
    else:
        actions_aug = None

    return obs_aug, actions_aug


"""
Symmetry functions for observations.
"""


def _transform_observations_left_right(
    obs: torch.Tensor, terms: tuple[str, ...], joint_names: tuple[str, ...]
) -> torch.Tensor:
    """Apply a left-right symmetry transformation to the observation tensor.

    This function negates the components of angular velocity, projected gravity,
    and velocity commands that change sign under left-right reflection. It also
    mirrors joint positions, joint velocities, and last actions for the ANYmal robot.
    The critic additionally observes base linear velocity, which is reflected
    along the same axis. If a height scan is present, the grid rows are reversed.

    Args:
        obs: The policy or critic observation tensor to be transformed.
        terms: The active observation terms in the group's concatenation order.
        joint_names: The robot's joint names, in the order of the joint observations.

    Returns:
        The transformed observation tensor with left-right symmetry applied.
    """
    perm, sign = _obs_symmetry("left_right", terms, joint_names, str(obs.device))
    return obs[:, perm] * sign


def _transform_observations_front_back(
    obs: torch.Tensor, terms: tuple[str, ...], joint_names: tuple[str, ...]
) -> torch.Tensor:
    """Apply a front-back symmetry transformation to the observation tensor.

    This function negates the components of angular velocity, projected gravity,
    and velocity commands that change sign under front-back reflection. It also
    mirrors joint positions, joint velocities, and last actions for the ANYmal robot.
    The critic additionally observes base linear velocity, which is reflected
    along the same axis. If a height scan is present, the grid columns are reversed.

    Args:
        obs: The policy or critic observation tensor to be transformed.
        terms: The active observation terms in the group's concatenation order.
        joint_names: The robot's joint names, in the order of the joint observations.

    Returns:
        The transformed observation tensor with front-back symmetry applied.
    """
    perm, sign = _obs_symmetry("front_back", terms, joint_names, str(obs.device))
    return obs[:, perm] * sign


"""
Symmetry functions for actions.
"""


def _transform_actions_left_right(actions: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
    """Applies a left-right symmetry transformation to the actions tensor.

    This function modifies the given actions tensor by applying transformations
    that represent a symmetry with respect to the left-right axis. This includes
    flipping the joint positions, joint velocities, and last actions for the
    ANYmal robot.

    Args:
        actions: The actions tensor to be transformed.
        joint_names: The robot's joint names, in the order of the actions.

    Returns:
        The transformed actions tensor with left-right symmetry applied.
    """
    perm, sign = _joint_symmetry("left_right", joint_names, str(actions.device))
    return actions[:, perm] * sign


def _transform_actions_front_back(actions: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
    """Applies a front-back symmetry transformation to the actions tensor.

    This function modifies the given actions tensor by applying transformations
    that represent a symmetry with respect to the front-back axis. This includes
    flipping the joint positions, joint velocities, and last actions for the
    ANYmal robot.

    Args:
        actions: The actions tensor to be transformed.
        joint_names: The robot's joint names, in the order of the actions.

    Returns:
        The transformed actions tensor with front-back symmetry applied.
    """
    perm, sign = _joint_symmetry("front_back", joint_names, str(actions.device))
    return actions[:, perm] * sign


"""
Helper functions for symmetry.

The ANYmal joints are named ``<side><end>_<joint>``, where the side is ``L`` (left) or ``R`` (right), the end is
``F`` (front) or ``H`` (hind), and the joint is ``HAA`` (hip abduction/adduction), ``HFE`` (hip flexion/extension)
or ``KFE`` (knee flexion/extension). The joint order of the articulation depends on the physics backend and on
:attr:`~isaaclab.assets.ArticulationCfg.joint_ordering`, so the mirrored joints are resolved by name:

* left-right: swap ``L`` and ``R`` and negate the ``HAA`` joints.
* front-back: swap ``F`` and ``H`` and negate the ``HFE`` and ``KFE`` joints.

Each transform is a column permutation and a sign per column: ``out[:, i] = sign[i] * x[:, perm[i]]``.
"""

# signs of the base lin vel, ang vel, projected gravity, and velocity command columns
_BASE_SIGNS = {
    "left_right": (1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1),
    "front_back": (-1, 1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1),
}
# side and end letters swapped, and joint types negated, per transform
_JOINT_SWAPS = {"left_right": str.maketrans("LR", "RL"), "front_back": str.maketrans("FH", "HF")}
_NEGATED_JOINTS = {"left_right": ("HAA",), "front_back": ("HFE", "KFE")}
# height-scan grid dimension flipped per transform, for the (11, 17) grid
_HEIGHT_SCAN_FLIP_DIM = {"left_right": 0, "front_back": 1}


def _joint_permutation(kind: str, joint_names: tuple[str, ...]) -> tuple[list[int], list[float]]:
    """Source joint index and sign of each joint for a transform, resolved from the joint names."""
    perm = [joint_names.index(name[:2].translate(_JOINT_SWAPS[kind]) + name[2:]) for name in joint_names]
    sign = [-1.0 if name[3:] in _NEGATED_JOINTS[kind] else 1.0 for name in joint_names]
    return perm, sign


@functools.cache
def _joint_symmetry(kind: str, joint_names: tuple[str, ...], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Column permutation and signs of a transform over the joints, cached per joint order and device."""
    perm, sign = _joint_permutation(kind, joint_names)
    return torch.tensor(perm, dtype=torch.long, device=device), torch.tensor(sign, device=device)


@functools.cache
def _obs_symmetry(
    kind: str, terms: tuple[str, ...], joint_names: tuple[str, ...], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Column permutation and signs cached per observation layout, joint order, and device."""
    # The policy omits the first three columns of the critic's base observations (linear velocity).
    sign = list(_BASE_SIGNS[kind] if "base_lin_vel" in terms else _BASE_SIGNS[kind][3:])
    perm = list(range(len(sign)))
    # Joint positions, joint velocities, and last actions follow the base observations.
    joint_perm, joint_sign = _joint_permutation(kind, joint_names)
    for _ in range(3):
        start = len(perm)
        perm.extend(start + joint for joint in joint_perm)
        sign.extend(joint_sign)
    if "height_scan" in terms:
        # The (11, 17) shape assumes an xy grid with size (1.6, 1.0) and resolution 0.1.
        start = len(perm)
        grid = torch.arange(start, start + 187).view(11, 17).flip(dims=[_HEIGHT_SCAN_FLIP_DIM[kind]])
        perm.extend(grid.flatten().tolist())
        sign.extend([1] * grid.numel())
    return (
        torch.tensor(perm, dtype=torch.long, device=device),
        torch.tensor(sign, device=device),
    )
