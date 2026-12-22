# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Load RSL-RL training snapshots and run the actor's CPU deployment graph."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import yaml
from rsl_rl.utils import resolve_class
from tensordict import TensorDict

Observations = Mapping[str, np.ndarray | torch.Tensor]


def load_run(directory: str | Path, iteration: int | None = None) -> tuple[dict, dict, Path]:
    """Return the environment config, agent config and checkpoint path for a training run.

    Omit the iteration to select the highest numbered checkpoint.
    """
    run_dir = Path(directory)
    params_dir = run_dir / "params"
    env_cfg = _read_config(params_dir / "env.yaml")
    agent_cfg = _read_config(params_dir / "agent.yaml")
    checkpoint = _latest_checkpoint(run_dir) if iteration is None else run_dir / f"model_{iteration}.pt"
    return env_cfg, agent_cfg, checkpoint


class Policy:
    """Deterministic RSL-RL policy for a single MuJoCo environment."""

    def __init__(
        self, checkpoint: str | Path, agent_cfg: dict, obs_shapes: Mapping[str, tuple[int, ...]], num_actions: int
    ) -> None:
        """Build the actor from unbatched observation shapes, including training-only groups."""
        self.num_actions = num_actions
        self.clip_actions = agent_cfg.get("clip_actions")

        # -- reconstruct the training actor
        obs = TensorDict({name: torch.zeros(1, *shape) for name, shape in obs_shapes.items()}, batch_size=[1])
        actor_cls, actor_kwargs = resolve_class(agent_cfg["actor"])
        actor = actor_cls(obs, agent_cfg["obs_groups"], "actor", num_actions, **actor_kwargs)

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        actor.load_state_dict(state["actor_state_dict"])
        actor.eval()

        # Auxiliary encoders can add input groups to the deployment graph.
        self.obs_groups = tuple(getattr(actor, "export_obs_groups", actor.obs_groups))
        self.model = actor.as_jit().eval()

    @torch.inference_mode()
    def __call__(self, observations: Observations) -> np.ndarray:
        """Pack unbatched groups in export order and return the action sent to the environment."""
        inputs = [torch.as_tensor(observations[name], dtype=torch.float32).reshape(1, -1) for name in self.obs_groups]
        action = self.model(torch.cat(inputs, dim=1))
        if self.clip_actions is not None:
            action = action.clamp(-self.clip_actions, self.clip_actions)
        return action[0].numpy()

    def reset(self) -> None:
        """Reset recurrent state when the exported model owns it."""
        self.model.reset()


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = {}
    for path in run_dir.glob("model_*.pt"):
        number = path.stem.removeprefix("model_")
        if number.isdecimal():
            checkpoints[int(number)] = path
    return checkpoints[max(checkpoints)]


def _read_config(path: Path) -> dict:
    with path.open() as stream:
        return yaml.load(stream, Loader=_SnapshotLoader)


class _SnapshotLoader(yaml.SafeLoader):
    """Isaac Lab saves tuple and slice values with Python-specific tags."""


_SnapshotLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node))
)
_SnapshotLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:builtins.slice", lambda loader, node: slice(*loader.construct_sequence(node))
)
