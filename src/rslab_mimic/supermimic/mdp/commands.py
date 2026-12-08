# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

"""Native Isaac Lab motion command and reference-state initialization.

Adapted from HybridRobotics/mjlab_research tracking commands (Apache-2.0).
"""

from __future__ import annotations

import math
from dataclasses import MISSING
from typing import Literal

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

from ..utils.kinematics.forward_kinematics import ForwardKinematics
from ..utils.motion_loader import MotionLoader


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg
    _env: ManagerBasedRLEnv

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )

        fk = ForwardKinematics(
            env.scene.stage,
            env.scene.env_prim_paths[0] + "/Robot",
            self.robot.joint_names,
            list(cfg.body_names),
            device=self.device,
        )
        # Explicit privileged conditioning; events write the values actually applied.
        self.domain_params = torch.zeros(self.num_envs, 4 + self.robot.num_joints, device=self.device)
        self.encoder_bias = torch.zeros(self.num_envs, self.robot.num_joints, device=self.device)
        self.motion = MotionLoader(self.cfg.motion_file, fk, device=self.device)
        # One fused kernel per call; env subsets of two or more share one graph.
        self._body_state = torch.compile(
            self.motion.body_state,
            dynamic=True,
            options={"max_fusion_size": 512},
            disable=not self.device.startswith("cuda"),
        )
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # The tracked bodies' reference states at ``time_steps``, without env origins.
        (
            self._body_pos_w,
            self._body_quat_w,
            self._body_lin_vel_w,
            self._body_ang_vel_w,
        ) = self._body_state(self.time_steps)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 3] = 1.0

        self.bin_count = int(self.motion.time_step_total // (0.2 / env.step_dt)) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        # The reset distribution of sampling_mode="external", uniform until
        # set_sampling_distribution sets it.
        self._external_probs = torch.full((self.bin_count,), 1.0 / self.bin_count, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)],
            device=self.device,
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

        self._pending_forward = False

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel.torch

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w.torch[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w.torch[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w.torch[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w.torch[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w.torch[:, self.robot_anchor_body_index]

    @property
    def yaw_offset_quat_w(self) -> torch.Tensor:
        """Yaw offset from the reference anchor to the robot anchor."""
        return yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))

    def _update_metrics(self) -> None:
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def _adaptive_sampling(self, env_ids: torch.Tensor) -> None:
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1),
                0,
                self.bin_count - 1,
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # Sample.
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()
        self._sample_bins(env_ids, sampling_probabilities)

    def set_sampling_distribution(self, probs: torch.Tensor) -> None:
        """Set the per-bin reset distribution of ``sampling_mode="external"``.

        ``probs`` contains one nonnegative weight per bin.
        """
        self._external_probs.copy_(probs / probs.sum())

    def _sample_bins(self, env_ids: torch.Tensor, sampling_probabilities: torch.Tensor) -> None:
        """Draw reset frames from a normalized per-bin distribution."""
        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)
        # Bins map to frames with int64 multiply-first math, which is exact for any
        # bin count. Frames stay before ``total``, the last frame.
        total = self.motion.time_step_total - 1
        lo = (sampled_bins * total) // self.bin_count
        hi = ((sampled_bins + 1) * total) // self.bin_count
        jitter = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
        self.time_steps[env_ids] = lo + (jitter * (hi - lo)).long()

        # Update metrics.
        entropy = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        normalized_entropy = entropy / math.log(self.bin_count) if self.bin_count > 1 else 1.0
        max_probability, max_bin_index = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = normalized_entropy
        self.metrics["sampling_top1_prob"][:] = max_probability
        self.metrics["sampling_top1_bin"][:] = max_bin_index.float() / self.bin_count

    def _uniform_sampling(self, env_ids: torch.Tensor) -> None:
        self.time_steps[env_ids] = torch.randint(
            0, self.motion.time_step_total - 1, (len(env_ids),), device=self.device
        )
        self.metrics["sampling_entropy"][:] = 1.0  # Maximum entropy for uniform.
        self.metrics["sampling_top1_prob"][:] = 1.0 / self.bin_count
        self.metrics["sampling_top1_bin"][:] = 0.5  # No specific bin preference.

    def _write_reference_state_to_sim(
        self,
        env_ids: torch.Tensor,
        root_pos: torch.Tensor,
        root_ori: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> None:
        """Clip joint positions and write root + joint state to sim."""
        soft_limits = self.robot.data.soft_joint_pos_limits.torch[env_ids]
        joint_pos = torch.clip(joint_pos, soft_limits[:, :, 0], soft_limits[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
        self.robot.write_root_link_state_to_sim(root_state, env_ids=env_ids)
        self.robot.reset(env_ids=env_ids)

    def _resample_command(self, env_ids: torch.Tensor | slice) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if self.cfg.sampling_mode == "start":
            self.time_steps[env_ids] = 0
            ends = self.motion.motion_ends
            if len(ends) > 1:
                # The first frame of a clip drawn uniformly at random.
                starts = torch.cat([ends.new_zeros(1), ends[:-1]])
                clips = torch.randint(len(starts), (len(env_ids),), device=self.device)
                self.time_steps[env_ids] = starts[clips]
        elif self.cfg.sampling_mode == "uniform":
            self._uniform_sampling(env_ids)
        elif self.cfg.sampling_mode == "external":
            self._sample_bins(env_ids, self._external_probs)
        else:
            self._adaptive_sampling(env_ids)

        # An env reset advances the command by one frame before the first observation,
        # so a reset frame is at most the frame before its clip's last frame.
        frames = self.time_steps[env_ids]
        on_last = torch.isin(frames, self.motion.motion_ends - 1)
        frames = torch.where(on_last, frames - 1, frames)
        self.set_time_steps(env_ids, frames)

        root_pos = self.body_pos_w[env_ids, 0].clone()
        root_ori = self.body_quat_w[env_ids, 0].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
        root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori = quat_mul(orientations_delta, root_ori)
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel += rand_samples[:, :3]
        root_ang_vel += rand_samples[:, 3:]

        joint_pos = self.joint_pos[env_ids].clone()
        joint_vel = self.joint_vel[env_ids]

        joint_pos += sample_uniform(
            lower=self.cfg.joint_position_range[0],
            upper=self.cfg.joint_position_range[1],
            size=joint_pos.shape,
            device=joint_pos.device,
        )

        self._write_reference_state_to_sim(
            env_ids,
            root_pos,
            root_ori,
            root_lin_vel,
            root_ang_vel,
            joint_pos,
            joint_vel,
        )
        self._pending_forward = True

    def set_time_steps(self, env_ids: torch.Tensor | slice, frames: torch.Tensor) -> None:
        """Move ``env_ids`` to ``frames`` and compute their tracked bodies there. A
        direct write to ``time_steps`` leaves the bodies at their previous frames."""
        self.time_steps[env_ids] = frames
        (
            self._body_pos_w[env_ids],
            self._body_quat_w[env_ids],
            self._body_lin_vel_w[env_ids],
            self._body_ang_vel_w[env_ids],
        ) = self._body_state(frames)

    def update_relative_body_poses(self) -> None:
        """Recompute ``body_pos_relative_w`` and ``body_quat_relative_w``.

        The reference body frames follow the current robot anchor heading.
        """
        delta_pos_w = self.robot_anchor_pos_w.clone()
        delta_pos_w[:, 2] = self.anchor_pos_w[:, 2]
        yaw = self.yaw_offset_quat_w[:, None].expand(-1, len(self.cfg.body_names), -1)
        self.body_quat_relative_w = quat_mul(yaw, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w[:, None] + quat_apply(yaw, self.body_pos_w - self.anchor_pos_w[:, None])

    def to_robot_heading(self, vec_w: torch.Tensor) -> torch.Tensor:
        """Rotate reference body vectors by the yaw offset between the anchors."""
        yaw = self.yaw_offset_quat_w[:, None].expand(-1, vec_w.shape[1], -1)
        return quat_apply(yaw, vec_w)

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        extras = super().reset(env_ids)
        # Reset-path resamples are followed by the env's own forward(); only
        # compute-path resamples (wraparound or timer expiry) need our refresh.
        self._pending_forward = False
        return extras

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        ids = env_ids
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        self.time_steps[ids] += 1
        self.set_time_steps(ids, self.time_steps[ids])

        # _resample_command writes qpos/qvel but does not refresh derived
        # quantities; forward() so update_relative_body_poses reads the
        # post-teleport robot anchor instead of the stale pre-resample pose.
        # Covers both the wraparound above and a timer-expiry resample that ran
        # in compute before this call.
        if self._pending_forward:
            self._pending_forward = False
            self._env.sim.forward()

        self.update_relative_body_poses()

        # Fold failure counts into the EMA only on the per-step update so
        # manual resets do not decay it faster.
        if env_ids is None and self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count = (
                self.cfg.adaptive_alpha * self._current_bin_failed
                + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
            )
            self._current_bin_failed.zero_()


@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type: type = MotionCommand
    asset_name: str = "robot"
    motion_file: str | list[str] = MISSING
    anchor_body_name: str = MISSING
    body_names: tuple[str, ...] = MISSING
    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    joint_position_range: tuple[float, float] = (-0.1, 0.1)
    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001
    sampling_mode: Literal["adaptive", "uniform", "start", "external"] = "external"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    debug_vis: bool = False
