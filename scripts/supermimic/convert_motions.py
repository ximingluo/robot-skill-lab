# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert G1 LaFAN CSV or BONES-SEED archives to SuperMimic packed motions.

BONES-SEED: 120 Hz, centimeters, extrinsic XYZ Euler angles and joint angles
in degrees. LaFAN: 30 Hz, meters, xyzw quaternions and joint angles in radians.
Output rotations are wxyz, velocities are in world coordinates, and each clip
is resampled independently so differences never cross motion boundaries.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing
import tarfile
import tempfile
import time
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import cache, partial
from itertools import islice
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from isal import igzip_threaded

from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_from_euler_xyz, quat_mul

from rslab_mimic.supermimic.utils import bones_filter

BONES_FPS = 120.0
JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
FIELD_WIDTHS = {
    "root_pos_w": 3,
    "root_quat_w": 4,
    "root_lin_vel_w": 3,
    "root_ang_vel_w": 3,
    "joint_pos": 29,
    "joint_vel": 29,
}


def iter_clips(source: Path) -> Iterator[tuple[str, BinaryIO]]:
    """Yield CSV streams in archive order or sorted relative-path order."""
    if source.name.endswith(".tar.gz"):
        with (
            igzip_threaded.open(source, "rb", threads=1) as compressed_stream,
            tarfile.open(fileobj=compressed_stream, mode="r|") as archive,
        ):
            for member in archive:
                if member.isfile() and member.name.endswith(".csv"):
                    with archive.extractfile(member) as stream:
                        yield str(Path(member.name).with_suffix("")), stream
    elif source.is_dir():
        for path in sorted(source.rglob("*.csv")):
            with path.open("rb") as stream:
                yield str(path.relative_to(source).with_suffix("")), stream
    elif source.suffix == ".csv":
        with source.open("rb") as stream:
            yield source.stem, stream
    else:
        raise ValueError(f"Unsupported motion source: {source}. Expected a directory, CSV file, or tar.gz archive.")


@torch.jit.script
def _quat_slerp_sequence(a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor, eps: float) -> torch.Tensor:
    """Run Isaac Lab's scalar SLERP in a compiled loop, preserving operation order.

    Adapted from isaaclab.utils.math.quat_slerp (BSD-3-Clause).
    Keep torch.dot and scalar interpolation coefficients: batched reductions can
    change the near-identical quaternion branch and the derived angular velocity.
    eps is four times the input dtype epsilon, supplied outside TorchScript.
    """
    result = torch.empty_like(a)
    for i in range(a.shape[0]):
        q1, q2 = a[i], b[i]
        tau = float(blend[i])
        if tau == 0.0:
            result[i] = q1
            continue
        elif tau == 1.0:
            result[i] = q2
            continue
        d = torch.dot(q1, q2)
        if abs(abs(d) - 1.0) < eps:
            result[i] = q1
            continue
        if d < 0.0:
            # Take the shorter arc without mutating the input quaternion.
            d = -d
            q2 = -q2
        angle = torch.acos(torch.clamp(d, -1, 1))
        if abs(angle) < eps:
            result[i] = q1
            continue
        isin = 1.0 / torch.sin(angle)
        q1 = q1 * torch.sin((1.0 - tau) * angle) * isin
        q2 = q2 * torch.sin(tau * angle) * isin
        result[i] = q1 + q2
    return result


class MotionConverter:
    """Upstream interpolation and finite differences, using native xyzw math."""

    def __init__(self, motion: torch.Tensor, input_fps: float, output_fps: float):
        self.input_fps = input_fps
        self.output_fps = output_fps
        self.input_dt = 1.0 / input_fps
        self.output_dt = 1.0 / output_fps
        self.device = motion.device
        self.motion_base_poss_input = motion[:, :3]
        self.motion_base_rots_input = motion[:, 3:7]
        self.motion_dof_poss_input = motion[:, 7:]
        self.input_frames = motion.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt
        self._interpolate_motion()
        self._compute_velocities()

    def _interpolate_motion(self):
        """Interpolates the motion to the output fps."""
        # Include the end point when it lands on the output grid. The tolerance stops
        # float rounding from dropping it (e.g. 2.3 / 0.02 = 114.99999999999999).
        num_frames = math.floor(self.duration / self.output_dt + 1e-6) + 1
        times = torch.arange(num_frames, device=self.device, dtype=torch.float32) * self.output_dt
        self.output_frames = times.shape[0]
        index_0, index_1, blend = self._compute_frame_blend(times)
        self.motion_base_poss = self._lerp(
            self.motion_base_poss_input[index_0],
            self.motion_base_poss_input[index_1],
            blend.unsqueeze(1),
        )
        self.motion_base_rots = self._slerp(
            self.motion_base_rots_input[index_0],
            self.motion_base_rots_input[index_1],
            blend,
        )
        self.motion_dof_poss = self._lerp(
            self.motion_dof_poss_input[index_0],
            self.motion_dof_poss_input[index_1],
            blend.unsqueeze(1),
        )

    def _lerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Linear interpolation between two tensors."""
        return a * (1 - blend) + b * blend

    def _slerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Spherical linear interpolation between two quaternions."""
        # SLERP is component-order invariant, but its float32 dot-product threshold
        # is not. Keep upstream wxyz reduction order, then return native xyzw.
        a, b = a[:, [3, 0, 1, 2]], b[:, [3, 0, 1, 2]]
        slerped_quats = _quat_slerp_sequence(a, b, blend, torch.finfo(a.dtype).eps * 4.0)
        return slerped_quats[:, [1, 2, 3, 0]]

    def _compute_frame_blend(self, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes the frame blend for the motion."""
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
        blend = phase * (self.input_frames - 1) - index_0
        return index_0, index_1, blend

    def _compute_velocities(self):
        """Computes the velocities of the motion."""
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)

    def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
        """Computes the derivative of a sequence of SO3 rotations.

        Args:
          rotations: shape (B, 4).
          dt: time step.
        Returns:
          shape (B, 3).
        """
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)

        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
        omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)  # repeat first and last sample
        return omega


def read_bones_motion(stream: BinaryIO) -> torch.Tensor:
    """Decode source poses in SI units, preserving all 120 Hz samples."""
    header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
    columns = [
        *[f"root_translate{axis}" for axis in "XYZ"],
        *[f"root_rotate{axis}" for axis in "XYZ"],
        *[f"{name}_dof" for name in JOINT_NAMES],
    ]
    data = torch.from_numpy(np.loadtxt(stream, delimiter=",", usecols=[header.index(name) for name in columns])).float()
    positions = data[:, :3] * 0.01
    angles = torch.deg2rad(data[:, 3:6])
    rotations = quat_from_euler_xyz(angles[:, 0], angles[:, 1], angles[:, 2])
    return torch.cat([positions, rotations, torch.deg2rad(data[:, 6:])], dim=-1)


@cache
def _feasibility_filter() -> bones_filter.FeasibilityFilter:
    # Each worker reuses its own MuJoCo model and scratch data across clips.
    return bones_filter.FeasibilityFilter(JOINT_NAMES, BONES_FPS)


def _check_bones(data: bytes) -> tuple[str | None, np.ndarray | None]:
    motion = read_bones_motion(io.BytesIO(data)).numpy()
    reason = _feasibility_filter().check(motion)
    return reason, None if reason else motion


def _convert_motion(motion: np.ndarray, input_fps: float, output_fps: float) -> dict[str, np.ndarray]:
    converter = MotionConverter(torch.from_numpy(motion), input_fps, output_fps)
    return {
        name: values.numpy()
        for name, values in {
            "root_pos_w": converter.motion_base_poss,
            "root_quat_w": converter.motion_base_rots[:, [3, 0, 1, 2]],
            "root_lin_vel_w": converter.motion_base_lin_vels,
            "root_ang_vel_w": converter.motion_base_ang_vels,
            "joint_pos": converter.motion_dof_poss,
            "joint_vel": converter.motion_dof_vels,
        }.items()
    }


def _ordered_map(function, items, num_workers: int):
    """Limit in-flight payloads while preserving archive order."""
    if num_workers == 1:
        for name, item in items:
            yield name, function(item)
        return

    # Spawn avoids inheriting PyTorch thread pools. Each worker uses one CPU thread.
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=torch.set_num_threads,
        initargs=(1,),
    ) as pool:
        pending = deque()
        for name, item in items:
            pending.append((name, pool.submit(function, item)))
            if len(pending) >= 2 * num_workers:
                name, future = pending.popleft()
                yield name, future.result()
        for name, future in pending:
            yield name, future.result()


def _filtered_bones(
    clips, metadata: Path, num_workers: int, cache_path: Path, rejected: dict[str, str]
) -> Iterator[tuple[str, np.ndarray]]:
    """Finish screening all source clips before yielding accepted 120 Hz poses."""
    support_clips = bones_filter.support_clip_names(metadata)

    def candidates():
        for name, stream in clips:
            reason = bones_filter.exclusion_reason(name, support_clips)
            if reason:
                rejected[name] = reason
            else:
                yield name, stream.read()

    # Spool accepted source poses so the archive is decompressed once and the entire
    # selection is final before resampling or computing packed velocities.
    accepted = []
    with cache_path.open("wb") as cache_file:
        for name, (reason, motion) in _ordered_map(_check_bones, candidates(), num_workers):
            if reason:
                rejected[name] = reason
            else:
                motion.tofile(cache_file)
                accepted.append((name, motion.shape))
            screened = len(accepted) + len(rejected)
            if screened % 10000 == 0:
                print(f"Screened {screened} motions, rejected {len(rejected)}", flush=True)

    print(f"Selected {len(accepted)} motions, rejected {Counter(rejected.values())}", flush=True)
    with cache_path.open("rb") as cache_file:
        for name, shape in accepted:
            yield name, np.fromfile(cache_file, dtype=np.float32, count=math.prod(shape)).reshape(shape)
    cache_path.unlink()


def _read_lafan(clips) -> Iterator[tuple[str, np.ndarray]]:
    for name, stream in clips:
        yield name, np.loadtxt(stream, delimiter=",").astype(np.float32)


def pack_motions(
    source: Path,
    output: Path,
    dataset: str,
    fps: float,
    max_motions: int | None,
    num_workers: int = 4,
    metadata: Path | None = None,
) -> None:
    """Stream clips to disk, then write NPY arrays without concatenating in RAM.

    Args:
        source: CSV file, directory, or tar.gz archive.
        output: Destination packed motion directory.
        dataset: Source layout, either ``bones_seed`` or ``lafan``.
        fps: Output sampling rate.
        max_motions: Number of clips to process, or None for the full dataset.
        num_workers: Conversion processes; 1 runs serially in the main process.
        metadata: BONES-SEED support annotations.
    """
    if output.exists():
        raise FileExistsError(output)
    rejected = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    names, ends = [], []
    frame_count = 0
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        with ExitStack() as stack:
            files = {key: stack.enter_context((temporary / f"{key}.bin").open("wb")) for key in FIELD_WIDTHS}
            clips = islice(iter_clips(source), max_motions)
            if dataset == "bones_seed":
                metadata = metadata or source.parent / "metadata/seed_metadata_v004.csv"
                motions = _filtered_bones(clips, metadata, num_workers, temporary / "poses.bin", rejected)
                input_fps = BONES_FPS
            elif dataset == "lafan":
                motions = _read_lafan(clips)
                input_fps = 30.0
            else:
                raise ValueError(f"Unsupported motion dataset: {dataset}")
            convert = partial(_convert_motion, input_fps=input_fps, output_fps=fps)
            for name, clip in _ordered_map(convert, motions, num_workers):
                for key, values in clip.items():
                    values.tofile(files[key])
                frame_count += len(clip["joint_pos"])
                names.append(name)
                ends.append(frame_count)
                if len(names) % 1000 == 0 or len(names) == 1:
                    print(f"{len(names)} motions, {frame_count} frames, {time.monotonic() - start:.1f}s", flush=True)
        if not names:
            raise ValueError("No motions selected for conversion.")

        packed = temporary / "packed"
        packed.mkdir()
        for key, width in FIELD_WIDTHS.items():
            data = np.memmap(temporary / f"{key}.bin", dtype=np.float32, mode="r", shape=(frame_count, width))
            np.save(packed / f"{key}.npy", data)
            del data
            (temporary / f"{key}.bin").unlink()
        np.save(packed / "motion_ends.npy", np.asarray(ends, dtype=np.int64))
        np.save(packed / "fps.npy", np.asarray(fps))
        (packed / "joint_names.json").write_text(json.dumps(JOINT_NAMES, indent=2) + "\n")
        (packed / "motion_names.json").write_text(json.dumps(names, indent=2) + "\n")
        if dataset == "bones_seed":
            (packed / "rejected.json").write_text(json.dumps(rejected, indent=2) + "\n")
        hashes = {}
        for path in sorted(packed.iterdir()):
            with path.open("rb") as stream:
                hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "dataset": dataset,
            "source": str(source.resolve()),
            "fps": fps,
            "source_fps": input_fps,
            "motions": len(names),
            "frames": frame_count,
            "filtering": "none",
            "position_interpolation": "linear",
            "rotation_interpolation": "SLERP",
            "velocity": "centered SO(3), repeated angular endpoints; torch.gradient for translations/joints",
            "upstream_revision": "379c55e88b1dec73f93943e524a879b2ebbf45c5",
            "quaternion_order": "wxyz",
            "sha256": hashes,
        }
        if dataset == "bones_seed":
            manifest.update(
                filtering="flat_ground_120hz", rejected=Counter(rejected.values()), metadata=str(metadata.resolve())
            )
        (packed / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        packed.rename(output)
    print(f"Saved {len(names)} motions ({frame_count} frames) to {output}", flush=True)


def main() -> None:
    """Parse conversion paths and sampling options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["bones_seed", "lafan"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="CSV file, directory, or tar.gz archive.")
    parser.add_argument("--metadata", type=Path, help="BONES-SEED metadata CSV with support prop annotations.")
    parser.add_argument("--output", type=Path, required=True, help="New packed motion directory.")
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--max_motions", type=int, help="Convert only the first N motions for a small subset.")
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Conversion processes (default: 4; 1 runs serially)."
    )
    args = parser.parse_args()
    pack_motions(args.input, args.output, args.dataset, args.fps, args.max_motions, args.num_workers, args.metadata)


if __name__ == "__main__":
    main()
