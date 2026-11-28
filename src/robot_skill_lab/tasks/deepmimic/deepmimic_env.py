# SPDX-License-Identifier: Apache-2.0
#
# Modified from MimicKit (https://github.com/xbpeng/MimicKit).

import numpy as np
import torch

from isaaclab.envs import DirectRLEnv

from .deepmimic_env_cfg import DeepMimicEnvCfg
from .utils import char_utils, torch_util
from .utils.anim import motion, motion_lib
from .utils.anim.usd_char_model import USDCharModel


class DeepMimicEnv(DirectRLEnv):
    """MimicKit motion tracking on Isaac Lab's Direct environment lifecycle.

    Motion and simulation tensors use xyzw quaternions. Motion tensors retain
    skeleton order; simulation indices and environment origins are mapped at the boundary.
    Actions are absolute joint position targets in radians, in motion DoF order,
    as in MimicKit's position-control mode.
    """

    cfg: DeepMimicEnvCfg

    ##
    # Initialization
    ##

    def __init__(self, cfg: DeepMimicEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # scene
        self.robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_forces"]

        # reference skeleton
        self._kin_char_model = USDCharModel(cfg.sim.device)
        self._kin_char_model.load(cfg.char_file)
        model = self._kin_char_model
        num_dofs = model.get_dof_size()
        num_joints = model.get_num_joints() - 1

        # skeleton-to-simulation indices
        joint_names = cfg.joint_names
        if joint_names is None:
            joint_names = [
                model.get_joint_name(j) for j in range(1, model.get_num_joints()) if model.get_joint_dof_dim(j) > 0
            ]
        body_names = cfg.body_names if cfg.body_names is not None else model.get_body_names()
        self._joint_ids = [self.robot.joint_names.index(name) for name in joint_names]
        self._body_ids = [self.robot.body_names.index(name) for name in body_names]
        self._contact_sensor_ids = [self._contact_sensor.body_names.index(name) for name in body_names]
        self._key_body_ids = torch.tensor(
            [model.get_body_id(name) for name in cfg.key_bodies], device=self.device, dtype=torch.long
        )
        self._contact_body_ids = torch.tensor(
            [model.get_body_id(name) for name in cfg.contact_bodies], device=self.device, dtype=torch.long
        )

        # reference motion
        self._tar_obs_steps = torch.tensor(cfg.tar_obs_steps, device=self.device, dtype=torch.long)
        self._motion_lib = motion_lib.MotionLib(
            motion_file=cfg.motion_file, kin_char_model=self._kin_char_model, device=self.device
        )
        self._motion_ids = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._motion_time_offsets = torch.zeros(self.num_envs, device=self.device)
        self._ref_root_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._ref_root_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self._ref_root_vel = torch.zeros_like(self._ref_root_pos)
        self._ref_root_ang_vel = torch.zeros_like(self._ref_root_pos)
        self._ref_body_pos = torch.zeros((self.num_envs, num_joints + 1, 3), device=self.device)
        self._ref_body_rot = torch.zeros((self.num_envs, num_joints + 1, 4), device=self.device)
        self._ref_joint_rot = torch.zeros((self.num_envs, num_joints, 4), device=self.device)
        self._ref_dof_pos = torch.zeros((self.num_envs, num_dofs), device=self.device)
        self._ref_dof_vel = torch.zeros_like(self._ref_dof_pos)

        # reward weights
        self._parse_joint_err_weights(cfg.joint_err_w)

        # action bounds
        limits = self.robot.data.joint_pos_limits.torch[0, self._joint_ids]
        mid = torch.zeros_like(limits[:, 0]) if cfg.zero_center_action else limits.mean(dim=-1)
        scale = 1.4 * torch.maximum(torch.abs(limits[:, 0] - mid), torch.abs(limits[:, 1] - mid))
        self._action_bound_low = mid - scale
        self._action_bound_high = mid + scale

        # Replace the initial placeholder spaces with dimensions from the loaded motion and actual observation.
        self.cfg.action_space = num_dofs
        self.cfg.observation_space = self._compute_obs().shape[-1]
        super()._configure_gym_env_spaces()

        # logging
        self.extras["log"] = {}

    def _parse_joint_err_weights(self, joint_err_w):
        num_joints = self._kin_char_model.get_num_joints()

        if joint_err_w is None:
            self._joint_err_w = torch.ones(num_joints - 1, device=self.device, dtype=torch.float32)
        else:
            self._joint_err_w = torch.tensor(joint_err_w, device=self.device, dtype=torch.float32)

        dof_size = self._kin_char_model.get_dof_size()
        self._dof_err_w = torch.zeros(dof_size, device=self.device, dtype=torch.float32)

        for j in range(1, num_joints):
            dof_dim = self._kin_char_model.get_joint_dof_dim(j)
            if dof_dim > 0:
                curr_w = self._joint_err_w[j - 1]
                dof_idx = self._kin_char_model.get_joint_dof_idx(j)
                self._dof_err_w[dof_idx : dof_idx + dof_dim] = curr_w
        return

    ##
    # Environment
    ##

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = torch.minimum(torch.maximum(actions, self._action_bound_low), self._action_bound_high)

    def _apply_action(self):
        self.robot.actuators.target_command.set_position_index(value=self.actions, joint_ids=self._joint_ids)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return {"policy": self._compute_obs()}

    def _get_rewards(self):
        if self.cfg.log_tracking_error:
            self._record_tracking_error()
        root_pos = self.robot.data.root_link_pos_w.torch - self.scene.env_origins
        root_rot = self.robot.data.root_link_quat_w.torch
        root_vel = self.robot.data.root_link_lin_vel_w.torch
        root_ang_vel = self.robot.data.root_link_ang_vel_w.torch
        dof_pos = self.robot.data.joint_pos.torch[:, self._joint_ids]
        dof_vel = self.robot.data.joint_vel.torch[:, self._joint_ids]
        body_pos = self.robot.data.body_link_pos_w.torch[:, self._body_ids] - self.scene.env_origins[:, None, :]

        joint_rot = self._kin_char_model.dof_to_rot(dof_pos)
        if len(self._key_body_ids) > 0:
            key_pos = body_pos[..., self._key_body_ids, :]
            ref_key_pos = self._ref_body_pos[..., self._key_body_ids, :]
        else:
            key_pos = torch.zeros([0], device=self.device)
            ref_key_pos = key_pos

        track_root_h = self.cfg.root_height_obs
        track_root = self._track_global_root()

        ref_root_rot = self._ref_root_rot
        ref_root_vel = self._ref_root_vel
        ref_root_ang_vel = self._ref_root_ang_vel

        pose_diff = torch_util.quat_diff_angle(joint_rot, self._ref_joint_rot)
        pose_err = torch.sum(self._joint_err_w * pose_diff * pose_diff, dim=-1)

        vel_diff = self._ref_dof_vel - dof_vel
        vel_err = torch.sum(self._dof_err_w * vel_diff * vel_diff, dim=-1)

        root_pos_diff = self._ref_root_pos - root_pos

        if not track_root:
            root_pos_diff[..., 0:2].zero_()

        if not track_root_h:
            root_pos_diff[..., 2].zero_()

        root_pos_err = torch.sum(root_pos_diff * root_pos_diff, dim=-1)

        if len(key_pos) > 0:
            key_pos = key_pos - root_pos.unsqueeze(-2)
            ref_key_pos = ref_key_pos - self._ref_root_pos.unsqueeze(-2)

        if not track_root:
            root_rot, root_vel, root_ang_vel, key_pos = char_utils.convert_to_local(
                root_rot, root_vel, root_ang_vel, key_pos
            )
            ref_root_rot, ref_root_vel, ref_root_ang_vel, ref_key_pos = char_utils.convert_to_local(
                ref_root_rot, ref_root_vel, ref_root_ang_vel, ref_key_pos
            )

        root_rot_err = torch_util.quat_diff_angle(root_rot, ref_root_rot)
        root_rot_err *= root_rot_err

        root_vel_diff = ref_root_vel - root_vel
        root_vel_err = torch.sum(root_vel_diff * root_vel_diff, dim=-1)

        root_ang_vel_diff = ref_root_ang_vel - root_ang_vel
        root_ang_vel_err = torch.sum(root_ang_vel_diff * root_ang_vel_diff, dim=-1)

        if len(key_pos) > 0:
            key_pos_diff = ref_key_pos - key_pos
            key_pos_err = torch.sum(key_pos_diff * key_pos_diff, dim=-1)
            key_pos_err = torch.sum(key_pos_err, dim=-1)
        else:
            key_pos_err = torch.zeros_like(pose_err)

        pose_r = torch.exp(-self.cfg.reward_pose_scale * pose_err)
        vel_r = torch.exp(-self.cfg.reward_vel_scale * vel_err)
        root_pose_r = torch.exp(-self.cfg.reward_root_pose_scale * (root_pos_err + 0.1 * root_rot_err))
        root_vel_r = torch.exp(-self.cfg.reward_root_vel_scale * (root_vel_err + 0.1 * root_ang_vel_err))
        key_pos_r = torch.exp(-self.cfg.reward_key_pos_scale * key_pos_err)

        r = (
            self.cfg.reward_pose_w * pose_r
            + self.cfg.reward_vel_w * vel_r
            + self.cfg.reward_root_pose_w * root_pose_r
            + self.cfg.reward_root_vel_w * root_vel_r
            + self.cfg.reward_key_pos_w * key_pos_r
        )  # fmt: skip

        return r

    def _get_dones(self):
        # DirectRLEnv calls this after physics and before rewards and automatic resets.
        self._update_ref_motion()
        motion_times = self._get_motion_times()
        motion_len = self._motion_lib.get_motion_length(self._motion_ids)
        motion_loop_mode = self._motion_lib.get_motion_loop_mode(self._motion_ids)
        motion_len_term = motion_loop_mode != motion.LoopMode.WRAP.value

        track_root = self._track_global_root()

        root_rot = self.robot.data.root_link_quat_w.torch
        body_pos = self.robot.data.body_link_pos_w.torch[:, self._body_ids] - self.scene.env_origins[:, None, :]
        ground_contact_forces = self._contact_sensor.data.net_forces_w.torch[:, self._contact_sensor_ids]

        time = self.episode_length_buf * self.step_dt
        ref_body_pos = self._ref_body_pos

        timeout = time >= self.cfg.episode_length_s

        motion_end = motion_times >= motion_len
        motion_end = torch.logical_and(motion_end, motion_len_term)
        failed = torch.zeros_like(timeout)

        if self.cfg.enable_early_termination:
            if self._contact_body_ids.shape[0] > 0:
                masked_contact_buf = ground_contact_forces.detach().clone()
                masked_contact_buf.index_fill_(1, self._contact_body_ids, 0)
                fall_contact = torch.any(torch.abs(masked_contact_buf) > 0.1, dim=-1)

                has_fallen = torch.any(fall_contact, dim=-1)
                failed = torch.logical_or(failed, has_fallen)

            if self.cfg.pose_termination:
                root_pos = body_pos[..., 0:1, :]
                tar_root_pos = ref_body_pos[..., 0:1, :]

                if not self.cfg.global_obs:
                    body_pos = body_pos[..., 1:, :] - root_pos
                    ref_body_pos = ref_body_pos[..., 1:, :] - tar_root_pos
                    body_pos = char_utils.convert_to_local_root_body_pos(root_rot, body_pos)
                    ref_body_pos = char_utils.convert_to_local_root_body_pos(self._ref_root_rot, ref_body_pos)

                elif not track_root:
                    body_pos = body_pos[..., 1:, :] - root_pos
                    ref_body_pos = ref_body_pos[..., 1:, :] - tar_root_pos

                body_pos_diff = ref_body_pos - body_pos
                body_pos_dist = torch.sum(body_pos_diff * body_pos_diff, dim=-1)
                body_pos_dist = torch.max(body_pos_dist, dim=-1)[0]
                pose_fail = body_pos_dist > self.cfg.pose_termination_dist * self.cfg.pose_termination_dist

                if track_root:
                    root_pos_diff = tar_root_pos - root_pos
                    root_pos_dist = torch.sum(root_pos_diff * root_pos_diff, dim=-1)
                    root_pos_fail = root_pos_dist > self.cfg.pose_termination_dist * self.cfg.pose_termination_dist
                    root_pos_fail = root_pos_fail.squeeze(-1)
                    pose_fail = torch.logical_or(pose_fail, root_pos_fail)

                failed = torch.logical_or(failed, pose_fail)

            # only fail after first timestep
            not_first_step = time > 0.0
            failed = torch.logical_and(failed, not_first_step)

        terminated = failed | motion_end
        return terminated, timeout & ~terminated

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._reset_ref_motion(env_ids)
        self._ref_state_init(env_ids)
        self.actions[env_ids] = self._ref_dof_pos[env_ids]
        self.robot.actuators.target_command.set_position_index(
            value=self.actions[env_ids], joint_ids=self._joint_ids, env_ids=env_ids
        )

    ##
    # Reference motion
    ##

    def _reset_ref_motion(self, env_ids):
        n = len(env_ids)
        motion_ids = self._motion_lib.sample_motions(n)

        if self.cfg.rand_reset:
            motion_times = self._motion_lib.sample_time(motion_ids)
        else:
            motion_times = torch.zeros(n, dtype=torch.float, device=self.device)
        self._motion_ids[env_ids] = motion_ids
        self._motion_time_offsets[env_ids] = motion_times

        root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel = self._motion_lib.calc_motion_frame(
            motion_ids, motion_times
        )

        self._ref_root_pos[env_ids] = root_pos
        self._ref_root_rot[env_ids] = root_rot
        self._ref_root_vel[env_ids] = root_vel
        self._ref_root_ang_vel[env_ids] = root_ang_vel
        self._ref_joint_rot[env_ids] = joint_rot
        self._ref_dof_vel[env_ids] = dof_vel

        ref_body_pos, ref_body_rot = self._kin_char_model.forward_kinematics(root_pos, root_rot, joint_rot)
        self._ref_body_pos[env_ids] = ref_body_pos
        self._ref_body_rot[env_ids] = ref_body_rot

        dof_pos = self._motion_lib.joint_rot_to_dof(joint_rot)
        self._ref_dof_pos[env_ids] = dof_pos
        return

    def _ref_state_init(self, env_ids):
        # Convert environment-local reference positions to simulation world positions.
        root_pose = torch.cat(
            (
                self._ref_root_pos[env_ids] + self.scene.env_origins[env_ids],
                self._ref_root_rot[env_ids],
            ),
            dim=-1,
        )
        root_velocity = torch.cat((self._ref_root_vel[env_ids], self._ref_root_ang_vel[env_ids]), dim=-1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(
            position=self._ref_dof_pos[env_ids], joint_ids=self._joint_ids, env_ids=env_ids
        )
        self.robot.write_joint_velocity_to_sim_index(
            velocity=self._ref_dof_vel[env_ids], joint_ids=self._joint_ids, env_ids=env_ids
        )

    def _get_motion_times(self, env_ids=None):
        if env_ids is None:
            motion_times = (self.episode_length_buf * self.step_dt) + self._motion_time_offsets
        else:
            motion_times = (self.episode_length_buf * self.step_dt)[env_ids] + self._motion_time_offsets[env_ids]
        return motion_times

    def _update_ref_motion(self):
        motion_ids = self._motion_ids
        motion_times = self._get_motion_times()
        root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel = self._motion_lib.calc_motion_frame(
            motion_ids, motion_times
        )

        self._ref_root_pos[:] = root_pos
        self._ref_root_rot[:] = root_rot
        self._ref_root_vel[:] = root_vel
        self._ref_root_ang_vel[:] = root_ang_vel
        self._ref_joint_rot[:] = joint_rot
        self._ref_dof_vel[:] = dof_vel

        ref_body_pos, ref_body_rot = self._kin_char_model.forward_kinematics(
            self._ref_root_pos, self._ref_root_rot, self._ref_joint_rot
        )
        self._ref_body_pos[:] = ref_body_pos
        self._ref_body_rot[:] = ref_body_rot

        self._ref_dof_pos[:] = self._motion_lib.joint_rot_to_dof(joint_rot)
        return

    def _fetch_tar_obs_data(self, motion_ids, motion_times):
        n = motion_ids.shape[0]
        num_steps = self._tar_obs_steps.shape[0]

        motion_times = motion_times.unsqueeze(-1)
        time_steps = self.step_dt * self._tar_obs_steps
        motion_times = motion_times + time_steps
        motion_ids_tiled = torch.broadcast_to(motion_ids.unsqueeze(-1), motion_times.shape)

        motion_ids_tiled = motion_ids_tiled.flatten()
        motion_times = motion_times.flatten()
        root_pos, root_rot, root_vel, root_ang_vel, joint_rot, dof_vel = self._motion_lib.calc_motion_frame(
            motion_ids_tiled, motion_times
        )

        root_pos = root_pos.reshape([n, num_steps, root_pos.shape[-1]])
        root_rot = root_rot.reshape([n, num_steps, root_rot.shape[-1]])
        joint_rot = joint_rot.reshape([n, num_steps, joint_rot.shape[-2], joint_rot.shape[-1]])

        return root_pos, root_rot, joint_rot

    def _track_global_root(self):
        return self.cfg.enable_tar_obs and self.cfg.global_obs

    ##
    # Computations
    ##

    def _compute_obs(self):
        motion_ids = self._motion_ids
        motion_times = self._get_motion_times()

        root_pos = self.robot.data.root_link_pos_w.torch - self.scene.env_origins
        root_rot = self.robot.data.root_link_quat_w.torch
        root_vel = self.robot.data.root_link_lin_vel_w.torch
        root_ang_vel = self.robot.data.root_link_ang_vel_w.torch
        dof_pos = self.robot.data.joint_pos.torch[:, self._joint_ids]
        dof_vel = self.robot.data.joint_vel.torch[:, self._joint_ids]
        body_pos = self.robot.data.body_link_pos_w.torch[:, self._body_ids] - self.scene.env_origins[:, None, :]

        joint_rot = self._kin_char_model.dof_to_rot(dof_pos)

        if len(self._key_body_ids) > 0:
            key_pos = body_pos[..., self._key_body_ids, :]
        else:
            key_pos = torch.zeros([0], device=self.device)

        char_obs = char_utils.compute_char_obs(
            root_pos=root_pos,
            root_rot=root_rot,
            root_vel=root_vel,
            root_ang_vel=root_ang_vel,
            joint_rot=joint_rot,
            dof_vel=dof_vel,
            key_pos=key_pos,
            global_obs=self.cfg.global_obs,
            root_height_obs=self.cfg.root_height_obs,
        )
        obs = [char_obs]

        if self.cfg.enable_phase_obs:
            motion_phase = self._motion_lib.calc_motion_phase(motion_ids, motion_times)
            phase_obs = self._compute_phase_obs(phase=motion_phase)
            obs.append(phase_obs)

        if self.cfg.enable_tar_obs:
            tar_root_pos, tar_root_rot, tar_joint_rot = self._fetch_tar_obs_data(motion_ids, motion_times)
            tar_root_pos_flat = torch.reshape(
                tar_root_pos, [tar_root_pos.shape[0] * tar_root_pos.shape[1], tar_root_pos.shape[-1]]
            )
            tar_root_rot_flat = torch.reshape(
                tar_root_rot, [tar_root_rot.shape[0] * tar_root_rot.shape[1], tar_root_rot.shape[-1]]
            )
            tar_joint_rot_flat = torch.reshape(
                tar_joint_rot,
                [tar_joint_rot.shape[0] * tar_joint_rot.shape[1], tar_joint_rot.shape[-2], tar_joint_rot.shape[-1]],
            )
            tar_body_pos_flat, _ = self._kin_char_model.forward_kinematics(
                tar_root_pos_flat, tar_root_rot_flat, tar_joint_rot_flat
            )
            tar_body_pos = torch.reshape(
                tar_body_pos_flat,
                [
                    tar_root_pos.shape[0],
                    tar_root_pos.shape[1],
                    tar_body_pos_flat.shape[-2],
                    tar_body_pos_flat.shape[-1],
                ],
            )

            if len(self._key_body_ids) > 0:
                tar_key_pos = tar_body_pos[..., self._key_body_ids, :]
            else:
                tar_key_pos = torch.zeros([0], device=self.device)

            if self.cfg.global_obs:
                ref_root_pos = root_pos
                ref_root_rot = root_rot
            else:
                ref_root_pos = tar_root_pos[..., 0, :]
                ref_root_rot = tar_root_rot[..., 0, :]

            tar_obs = self._compute_tar_obs(
                ref_root_pos=ref_root_pos,
                ref_root_rot=ref_root_rot,
                root_pos=tar_root_pos,
                root_rot=tar_root_rot,
                joint_rot=tar_joint_rot,
                key_pos=tar_key_pos,
            )

            tar_obs = torch.reshape(tar_obs, [tar_obs.shape[0], tar_obs.shape[1] * tar_obs.shape[2]])
            obs.append(tar_obs)

        return torch.cat(obs, dim=-1)

    def _compute_phase_obs(self, phase):
        phase_obs = phase.unsqueeze(-1)

        # positional embedding of phase
        if self.cfg.num_phase_encoding > 0:
            pe_exp = torch.arange(self.cfg.num_phase_encoding, device=phase.device, dtype=phase.dtype)
            pe_scale = 2.0 * np.pi * torch.pow(2.0, pe_exp)
            pe_scale = pe_scale.unsqueeze(0)
            pe_val = phase.unsqueeze(-1) * pe_scale
            pe_sin = torch.sin(pe_val)
            pe_cos = torch.cos(pe_val)

            phase_obs = torch.cat((phase_obs, pe_sin, pe_cos), dim=-1)

        return phase_obs

    def _compute_tar_obs(self, ref_root_pos, ref_root_rot, root_pos, root_rot, joint_rot, key_pos):
        ref_root_pos = ref_root_pos.unsqueeze(-2)
        root_pos_obs = root_pos - ref_root_pos

        if len(key_pos) > 0:
            key_pos = key_pos - root_pos.unsqueeze(-2)

        if not self.cfg.global_obs:
            heading_inv_rot = torch_util.calc_heading_quat_inv(ref_root_rot)
            heading_inv_rot_expand = heading_inv_rot.unsqueeze(-2)
            heading_inv_rot_expand = heading_inv_rot_expand.repeat((1, root_pos.shape[1], 1))
            heading_inv_rot_flat = heading_inv_rot_expand.reshape(
                (heading_inv_rot_expand.shape[0] * heading_inv_rot_expand.shape[1], heading_inv_rot_expand.shape[2])
            )
            root_pos_obs_flat = torch.reshape(
                root_pos_obs, [root_pos_obs.shape[0] * root_pos_obs.shape[1], root_pos_obs.shape[2]]
            )
            root_pos_obs_flat = torch_util.quat_rotate(heading_inv_rot_flat, root_pos_obs_flat)
            root_pos_obs = torch.reshape(root_pos_obs_flat, root_pos.shape)

            root_rot = torch_util.quat_mul(heading_inv_rot_expand, root_rot)

            if len(key_pos) > 0:
                heading_inv_rot_expand = heading_inv_rot_expand.unsqueeze(-2)
                heading_inv_rot_expand = heading_inv_rot_expand.repeat((1, 1, key_pos.shape[2], 1))
                heading_inv_rot_flat = heading_inv_rot_expand.reshape(
                    (
                        heading_inv_rot_expand.shape[0]
                        * heading_inv_rot_expand.shape[1]
                        * heading_inv_rot_expand.shape[2],
                        heading_inv_rot_expand.shape[3],
                    )
                )
                key_pos_flat = key_pos.reshape(
                    (key_pos.shape[0] * key_pos.shape[1] * key_pos.shape[2], key_pos.shape[3])
                )
                key_pos_flat = torch_util.quat_rotate(heading_inv_rot_flat, key_pos_flat)
                key_pos = key_pos_flat.reshape(key_pos.shape)

        if self.cfg.root_height_obs:
            root_pos_obs[..., 2] = root_pos[..., 2]
        else:
            root_pos_obs = root_pos_obs[..., :2]

        root_rot_flat = torch.reshape(root_rot, [root_rot.shape[0] * root_rot.shape[1], root_rot.shape[2]])
        root_rot_obs_flat = torch_util.quat_to_tan_norm(root_rot_flat)
        root_rot_obs = torch.reshape(
            root_rot_obs_flat, [root_rot.shape[0], root_rot.shape[1], root_rot_obs_flat.shape[-1]]
        )

        joint_rot_flat = torch.reshape(
            joint_rot, [joint_rot.shape[0] * joint_rot.shape[1] * joint_rot.shape[2], joint_rot.shape[3]]
        )
        joint_rot_obs_flat = torch_util.quat_to_tan_norm(joint_rot_flat)
        joint_rot_obs = torch.reshape(
            joint_rot_obs_flat,
            [joint_rot.shape[0], joint_rot.shape[1], joint_rot.shape[2] * joint_rot_obs_flat.shape[-1]],
        )

        obs = [root_pos_obs, root_rot_obs, joint_rot_obs]
        if len(key_pos) > 0:
            key_pos = torch.reshape(key_pos, [key_pos.shape[0], key_pos.shape[1], key_pos.shape[2] * key_pos.shape[3]])
            obs.append(key_pos)

        obs = torch.cat(obs, dim=-1)

        return obs

    ##
    # Logging
    ##

    def _record_tracking_error(self):
        root_pos = self.robot.data.root_link_pos_w.torch - self.scene.env_origins
        root_rot = self.robot.data.root_link_quat_w.torch
        root_vel = self.robot.data.root_link_lin_vel_w.torch
        root_ang_vel = self.robot.data.root_link_ang_vel_w.torch
        dof_vel = self.robot.data.joint_vel.torch[:, self._joint_ids]
        body_pos = self.robot.data.body_link_pos_w.torch[:, self._body_ids] - self.scene.env_origins[:, None, :]
        body_rot = self.robot.data.body_link_quat_w.torch[:, self._body_ids]

        ref_body_pos = self._ref_body_pos

        body_pos = body_pos - root_pos.unsqueeze(-2)
        ref_body_pos = ref_body_pos - self._ref_root_pos.unsqueeze(-2)

        root_pos_diff = self._ref_root_pos - root_pos
        root_pos_err = torch.linalg.vector_norm(root_pos_diff, dim=-1)

        body_rot_diff = torch_util.quat_diff_angle(body_rot, self._ref_body_rot)
        body_rot_err = torch.abs(body_rot_diff)
        body_rot_err = torch.mean(body_rot_err, dim=-1)

        body_pos_diff = ref_body_pos - body_pos
        body_pos_diff_l2 = torch.linalg.vector_norm(body_pos_diff, dim=-1)
        body_pos_err = torch.mean(body_pos_diff_l2, dim=-1)

        root_rot_diff = torch_util.quat_diff_angle(root_rot, self._ref_root_rot)
        root_rot_err = torch.abs(root_rot_diff)

        dof_vel_diff = self._ref_dof_vel - dof_vel
        dof_vel_err = torch.mean(torch.abs(dof_vel_diff), dim=-1)

        root_vel_diff = self._ref_root_vel - root_vel
        root_vel_err = torch.mean(torch.abs(root_vel_diff), dim=-1)

        root_ang_vel_diff = self._ref_root_ang_vel - root_ang_vel
        root_ang_vel_err = torch.mean(torch.abs(root_ang_vel_diff), dim=-1)

        tracking_error = torch.stack(
            [root_pos_err, root_rot_err, body_pos_err, body_rot_err, dof_vel_err, root_vel_err, root_ang_vel_err],
            dim=-1,
        )

        names = ("root_pos", "root_rot", "body_pos", "body_rot", "dof_vel", "root_vel", "root_ang_vel")
        self.extras["log"].update({f"Tracking/{name}": tracking_error[:, i].mean() for i, name in enumerate(names)})

        return
