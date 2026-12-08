# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Explicit W&B artifact download and checkpoint upload."""

from pathlib import Path


def download_artifact(name: str, root: str) -> Path:
    """Download a named artifact through W&B's own cache."""
    import wandb

    return Path(wandb.Api().artifact(name).download(root=root))


def log_model_artifact(files: list[str]) -> None:
    """Upload a checkpoint version; retained versions are managed by the user."""
    import wandb

    artifact = wandb.Artifact(f"model-{wandb.run.id}", type="model")
    for path in files:
        artifact.add_file(path)
    wandb.run.log_artifact(artifact)
