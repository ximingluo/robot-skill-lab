# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry of observations and actions for Go2W velocity tracking."""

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

    This function doubles the batch by appending a left-right reflection of each sample.
    Go2W uses different default angles for the front and rear legs, so a front-back
    reflection would change the nominal stance.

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
        # Repeat the original batch, leaving the first copy and the CTS routing mask unchanged.
        obs_aug = obs.repeat(2)

        # policy, critic and auxiliary observation groups
        for group in ("policy", "critic", "estimator_targets", "rma_obs", "cts_obs"):
            if group not in obs:
                continue
            terms = tuple(env.unwrapped.observation_manager.active_terms[group])

            # -- left-right
            obs_aug[group][batch_size : 2 * batch_size] = _transform_observations_left_right(
                obs[group], terms, joint_names, env
            )
    else:
        obs_aug = None

    # actions
    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = actions.new_empty(batch_size * 2, actions.shape[1])
        # -- original
        actions_aug[:batch_size] = actions[:]
        # -- left-right
        actions_aug[batch_size : 2 * batch_size] = _transform_actions_left_right(actions, joint_names)
    else:
        actions_aug = None

    return obs_aug, actions_aug


"""
Symmetry functions for observations.
"""


def _transform_observations_left_right(
    obs: torch.Tensor,
    terms: tuple[str, ...],
    joint_names: tuple[str, ...],
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """Reflect each observation frame along its feature dimension, preserving time order.

    Args:
        obs: A single observation group, shaped (batch, features) or (batch, history, features).
        terms: Active terms in the group's concatenation order.
        joint_names: Joint names in articulation order.
        env: The environment providing the height scanner grid for rough terrain.

    Returns:
        The transformed observation tensor with left-right symmetry applied.
    """
    scan = None
    if "height_scan" in terms:
        grid = env.unwrapped.cfg.scene.height_scanner.pattern_cfg
        nx, ny = (round(size / grid.resolution) + 1 for size in grid.size)
        scan = (nx, ny, grid.ordering)

    perm, sign = _obs_symmetry(terms, joint_names, scan, obs.device)
    if obs.shape[-1] != perm.numel():
        raise ValueError(f"Expected {perm.numel()} features for {terms}, got {obs.shape[-1]}.")
    return obs.index_select(-1, perm) * sign


"""
Symmetry functions for actions.
"""


def _transform_actions_left_right(actions: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
    """Swap left and right actions and negate the hip roll targets.

    Both wheel axes point along the local Y axis. A forward wheel command therefore
    keeps its sign when transferred to the opposite side.
    """
    perm, sign = _action_symmetry(joint_names, actions.device)
    return actions.index_select(-1, perm) * sign


"""
Helper functions for symmetry.

Go2W joint names start with FL, FR, RL or RR. The second letter identifies the side.
Each transform selects a source column and a sign for every output column, so that
out[..., i] = sign[i] * x[..., perm[i]].
"""

# Reflection across the XZ plane reverses lateral velocity and gravity, roll rate and yaw rate.
_BASE_SIGNS = {
    "base_lin_vel": (1, -1, 1),
    "base_ang_vel": (-1, 1, -1),
    "projected_gravity": (1, -1, 1),
    "velocity_commands": (1, -1, -1),
}
_SIDE_SWAP = str.maketrans("LR", "RL")


def _joint_permutation(joint_names: tuple[str, ...]) -> tuple[list[int], list[float]]:
    """Resolve each mirrored joint within the supplied joint order."""
    perm = [joint_names.index(name[0] + name[1].translate(_SIDE_SWAP) + name[2:]) for name in joint_names]
    sign = [-1.0 if name.endswith("_hip_joint") else 1.0 for name in joint_names]
    return perm, sign


def _action_joint_names(joint_names: tuple[str, ...]) -> tuple[str, ...]:
    """The action manager concatenates 12 leg position targets and 4 wheel velocity targets."""
    legs = tuple(name for name in joint_names if not name.endswith("_foot_joint"))
    wheels = tuple(name for name in joint_names if name.endswith("_foot_joint"))
    return legs + wheels


def _rma_permutation(joint_names: tuple[str, ...]) -> tuple[list[int], list[float]]:
    """Mirror the privileged dynamics and terrain features in RMAObservations order."""
    # Base mass and center of mass. Only the lateral COM offset changes sign.
    perm = [0, 1, 2, 3]
    sign = [1.0, 1.0, -1.0, 1.0]

    # Stiffness and damping follow actuator order. Both swap sides without changing sign.
    gain_perm, _ = _joint_permutation(_action_joint_names(joint_names))
    for _ in range(2):
        start = len(perm)
        perm.extend(start + joint for joint in gain_perm)
        sign.extend([1.0] * len(gain_perm))

    # Mean friction and maximum terrain height are invariant under reflection.
    start = len(perm)
    perm.extend([start, start + 1])
    sign.extend([1.0, 1.0])
    return perm, sign


@functools.cache
def _action_symmetry(joint_names: tuple[str, ...], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache the action permutation and signs per articulation order and device."""
    perm, sign = _joint_permutation(_action_joint_names(joint_names))
    return torch.tensor(perm, device=device), torch.tensor(sign, device=device)


@functools.cache
def _obs_symmetry(
    terms: tuple[str, ...],
    joint_names: tuple[str, ...],
    scan: tuple[int, int, str] | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache the observation permutation and signs in the order used by the observation manager."""
    # Joint positions omit wheel angles. Velocities include all joints in articulation order.
    joint_groups = {
        "joint_pos": tuple(name for name in joint_names if not name.endswith("_foot_joint")),
        "joint_vel": joint_names,
        "joint_effort": joint_names,
        "joint_acc": joint_names,
        "actions": _action_joint_names(joint_names),
    }
    perm, sign = [], []
    for term in terms:
        if term in _BASE_SIGNS:
            term_perm = [0, 1, 2]
            term_sign = _BASE_SIGNS[term]
        elif term in joint_groups:
            term_perm, term_sign = _joint_permutation(joint_groups[term])
        elif term == "feet_contact_forces":
            # Swap FL/FR and RL/RR, reversing the lateral component of each base-frame force.
            term_perm = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
            term_sign = [1.0, -1.0, 1.0] * 4
        elif term == "height_scan":
            # Reverse the lateral axis, which is the row axis for XY grids and the column axis for YX grids.
            if scan is None:
                raise ValueError("The height_scan observation requires a height scanner grid.")
            nx, ny, ordering = scan
            grid = torch.arange(nx * ny)
            grid = grid.view(ny, nx).flip(0) if ordering == "xy" else grid.view(nx, ny).flip(1)
            term_perm = grid.flatten().tolist()
            term_sign = [1.0] * grid.numel()
        elif term == "environment":
            term_perm, term_sign = _rma_permutation(joint_names)
        else:
            raise ValueError(f"Unknown Go2W observation term: {term}")

        # Convert term-local indices to columns of the concatenated observation.
        start = len(perm)
        perm.extend(start + index for index in term_perm)
        sign.extend(term_sign)

    return torch.tensor(perm, device=device), torch.tensor(sign, dtype=torch.float, device=device)
