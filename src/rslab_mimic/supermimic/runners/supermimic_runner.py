# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream revisions and native Isaac Lab adaptations.

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from tensordict import TensorDict

from isaaclab.utils import configclass, replace_slices_with_strings
from isaaclab.utils.io import dump_yaml

from rslab_mimic.supermimic.envs.world_model_env import WorldModelEnv, sample_start
from rslab_mimic.supermimic.learners.policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
    BpttPolicyLearner,
    BpttPolicyLearnerCfg,
)
from rslab_mimic.supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from rslab_mimic.supermimic.models.networks import Dynamics, MultiEncoderAE, build_mlp
from rslab_mimic.supermimic.models.representations import StateRepresentation, create_representation
from rslab_mimic.supermimic.models.task_spec import (
    TasksCfg,
    VelocityTaskCfg,
    build_actor_obs_td,
    resolve_task_specs,
)
from rslab_mimic.supermimic.runners.exporter import export_actor_as_onnx
from rslab_mimic.supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from rslab_mimic.supermimic.runners.runner_utils import extract_action_scale_offset
from rslab_mimic.supermimic.storage.replay_buffer import FieldSpec, ReplayBuffer
from rslab_mimic.supermimic.utils.logger import Logger
from rslab_mimic.supermimic.utils.wandb_artifacts import log_model_artifact

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

    from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg


@configclass
class SuperMimicRunnerCfg:
    logger: Literal["tensorboard", "console", "wandb"] = "tensorboard"
    export_onnx: bool = False
    wandb_project: str = "supermimic"
    experiment_name: str = "default"
    run_name: str | None = None
    buffer_size: int = 1000
    representation: str = "gencoord"  # "gencoord" or "maxcoord"
    actor_obs: str = "rep_state"  # "rep_state" or "proprio"
    log_interval: int = 10
    save_interval: int = 1000
    history_length: int = 1
    termination_softness: float = 0.05
    dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
    max_iterations: int = 1000000
    replay_ratio: int = 16
    latent_dim: int = 32
    actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 128)
    latent_bc_weight: float = 1e-1
    """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables."""
    tasks: TasksCfg = field(default_factory=TasksCfg)
    """Per-task hyperparameters."""
    slot_mix: dict[str, float] = field(default_factory=lambda: {"motion": 1.0, "velocity": 0.0})
    """Fractional slot allocation per task. Must sum to 1.0."""
    policy: BpttPolicyLearnerCfg | ActorCriticPolicyLearnerCfg = field(default_factory=ActorCriticPolicyLearnerCfg)

    sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
    """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or uniform/adaptive/start sampling.
  The task uses external sampling when the runner owns return-based weights."""
    return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)


def load_runner_cfg(path: Path) -> SuperMimicRunnerCfg:
    """Read the exact current checkpoint schema and explicit policy variant."""
    values = json.loads(path.read_text())
    policy_type = values.pop("policy_type")
    policy_class = {"actor_critic": ActorCriticPolicyLearnerCfg, "bptt": BpttPolicyLearnerCfg}[policy_type]
    values["policy"] = policy_class(**values["policy"])
    values["wm"] = WorldModelLearnerCfg(**values["wm"])
    values["tasks"] = TasksCfg(velocity=VelocityTaskCfg(**values["tasks"]["velocity"]))
    values["return_sampler"] = ReturnSamplerCfg(**values["return_sampler"])
    return SuperMimicRunnerCfg(**values)


@dataclass
class WorldModel:
    """The world model plus the env dimensions that sized it."""

    representation: StateRepresentation
    dynamics: Dynamics
    domain_params_dim: int
    num_goals: int
    num_actions: int

    def bundle(self) -> dict[str, dict[str, torch.Tensor]]:
        """The ``world_model.pt`` contents."""
        return {
            "dynamics": self.dynamics.state_dict(),
        }

    def load_bundle(self, bundle: dict[str, dict[str, torch.Tensor]]) -> None:
        """Load a ``world_model.pt`` bundle."""
        self.dynamics.load_state_dict(bundle["dynamics"])


def build_world_model(cfg: SuperMimicRunnerCfg, env: ManagerBasedRLEnv, device: str) -> WorldModel:
    """Construct the representation and dynamics for ``env`` sized by ``cfg``.

    Resets ``env`` to read its observation dimensions.
    """
    obs, _ = env.reset()
    num_full_state = obs["full_state"].shape[-1]
    num_goals = obs["goal"].shape[-1]
    num_actions = env.action_manager.total_action_dim

    print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

    domain_params_dim = obs["domain_params"].shape[-1]

    default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos.torch[0].to(device)
    representation = create_representation(
        cfg.representation,
        num_full_state,
        num_actions,
        env.unwrapped.step_dt,
        env.unwrapped.cfg.decimation,
        default_joint_pos,
        actor_obs_mode=cfg.actor_obs,
    ).to(device)

    representation.bind(env.unwrapped)

    print(
        f"[INFO] Representation: {cfg.representation} "
        f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
        f"pred={representation.prediction_dim})"
    )

    action_scale, action_offset = extract_action_scale_offset(env)
    dynamics = Dynamics(
        representation,
        num_actions,
        domain_params_dim,
        action_scale,
        action_offset,
        hidden_dims=cfg.dynamics_hidden_dims,
    ).to(device)

    return WorldModel(
        representation=representation,
        dynamics=dynamics,
        domain_params_dim=domain_params_dim,
        num_goals=num_goals,
        num_actions=num_actions,
    )


def build_actor(cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str) -> MultiEncoderAE:
    """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``."""
    representation = wm.representation
    obs_dim = (
        representation.rep_state_dim if cfg.actor_obs == "rep_state" else representation.proprio_obs_dim(wm.num_actions)
    )
    return MultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=wm.num_actions,
        task_specs=resolve_task_specs(cfg.tasks, representation, wm.num_goals, device),
        slot_mix=cfg.slot_mix,
        latent_dim=cfg.latent_dim,
        hidden_dims=cfg.actor_hidden_dims,
        latent_bc_weight=cfg.latent_bc_weight,
        history_length=cfg.history_length,
    ).to(device)


class Ratio:
    def __init__(self, ratio: float) -> None:
        self._ratio = ratio
        self._prev: int | None = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self._ratio == 0:
            return 0
        if self._ratio < 0:
            return 1
        if self._prev is None:
            self._prev = step
            return 1
        repeats = int((step - self._prev) * self._ratio)
        self._prev += repeats / self._ratio
        return repeats


class SuperMimicRunner:
    """Trains the world model and the multi-encoder actor.

    Each task owns a contiguous slot of the env batch and its own goal encoder.
    All tasks share the motion-tracking reward.
    """

    cfg: SuperMimicRunnerCfg

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        cfg: SuperMimicRunnerCfg,
        task_id: str,
        *,
        env_cfg: ManagerBasedRLEnvCfg,
        device: str = "cuda:0",
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.task_id = task_id
        self.env_cfg = env_cfg
        self.device = device

        self._init_common()
        self._init_policy()

        self.logger = Logger(
            run_name=cfg.run_name,
            num_envs=env.num_envs,
            max_episode_length=env.max_episode_length,
            device=device,
        )

    def _init_common(self) -> None:
        wm = build_world_model(self.cfg, self.env, self.device)
        self._wm = wm
        self._representation = wm.representation
        self._dynamics = wm.dynamics
        self._domain_params_dim = wm.domain_params_dim
        self._num_goals = wm.num_goals
        self._num_actions = wm.num_actions

        self.action_manager = self.env.unwrapped.action_manager
        self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
        self.motion = self.motion_cmd.motion

        self.replay_buffer = ReplayBuffer(
            schema=self._buffer_schema(),
            buffer_size=self.cfg.buffer_size,
            num_envs=self.env.num_envs,
            device=self.device,
        )
        self.world_model_learner = WorldModelLearner(
            self._dynamics, self._representation, self.cfg.wm, device=self.device
        )

        self._pending_norm_updates: list[tuple] = []
        self._sim_history: torch.Tensor | None = None

    def _seed_sim_history(self) -> None:
        """Seed the real-sim obs-history ring with the noised current sensor."""
        if self.cfg.history_length == 1:
            return
        seed = self._representation.add_proprio_noise(self.env.obs_buf["actor"].to(self.device))
        self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

    def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
        """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
        history_length > 1 needs ``_seed_sim_history()`` first."""
        if self.cfg.history_length == 1:
            return sensor.unsqueeze(1)
        return self._sim_history

    def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
        """Append the noised next sensor; rows whose episode just reset repeat that
        single realization, matching the warm-start padding."""
        if self.cfg.history_length == 1:
            return
        next_sensor = self._representation.add_proprio_noise(next_actor)
        shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
        reset = dones.bool().view(-1, 1, 1)
        self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

    @property
    def _stores_actor_obs(self) -> bool:
        """The buffer carries the real sensor only for its sole reader, the
        history warm-start (``sample_start``)."""
        return self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1

    def _buffer_schema(self) -> dict[str, FieldSpec]:
        """Replay buffer fields."""
        schema = {
            "state": FieldSpec(self._representation.full_state_dim),
            "action": FieldSpec(self._num_actions),
            "prev_action": FieldSpec(self._num_actions),
            "motion_time": FieldSpec(dtype=torch.long),
            "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool),
        }
        if self._stores_actor_obs:
            schema["actor_obs"] = FieldSpec(self._representation.proprio_obs_dim(self._num_actions))
        schema["domain_params"] = FieldSpec(self._domain_params_dim)
        return schema

    def _step_and_store(
        self,
        actions: torch.Tensor,
        curr_states: torch.Tensor,
        actor_td: TensorDict,
        extra_fields: dict[str, torch.Tensor],
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
        """Step the env, write the transition to the replay buffer and queue
        ``actor_td`` for the actor-normalizer update."""
        motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
        motion_times = motion_cmd.time_steps.clone()

        raw_actions = actions.detach().clone()
        prev_action = self.action_manager.action.clone()

        next_obs, rewards, terminated, truncated, extras = self.env.step(actions)
        dones = terminated | truncated

        fields: dict[str, torch.Tensor] = {
            "state": curr_states,
            "action": raw_actions,
            "prev_action": prev_action,
            "motion_time": motion_times,
            "terminated": terminated,
            "truncated": truncated,
            **extra_fields,
        }
        self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

        self._pending_norm_updates.append((curr_states.clone(), raw_actions.clone(), actor_td.detach().clone()))
        return next_obs, rewards, dones, extras

    def _flush_normalization(self) -> None:
        """Apply queued normalizer updates. Call outside ``inference_mode()``."""
        if not self._pending_norm_updates:
            return
        states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
        self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
        self._update_actor_normalization(actor_inputs)
        self._pending_norm_updates.clear()

    def _create_log_dir(self) -> Path:
        """Create and return a timestamped log directory."""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = Path("logs", "mimic", "supermimic", self.cfg.experiment_name, timestamp)
        log_dir.mkdir(parents=True)
        print(f"[INFO] Logging to {log_dir}")
        return log_dir

    def _init_wandb(self, log_dir: Path) -> None:
        """Initialize the explicitly selected W&B logger."""
        import wandb

        wandb.init(
            project=self.cfg.wandb_project,
            name=self.cfg.run_name or f"{self.task_id}-{log_dir.name}",
            config=asdict(self.cfg),
        )

    def save(self, log_dir: Path) -> None:
        """Save the current native model format, without legacy schema inference."""

        dump_yaml(str(log_dir / "env_cfg.yaml"), replace_slices_with_strings(self.env_cfg.to_dict()))
        torch.save(self._wm.bundle(), log_dir / "world_model.pt")
        torch.save(self.policy_learner.actor.state_dict(), log_dir / "actor.pt")
        if isinstance(self.policy_learner, ActorCriticPolicyLearner):
            torch.save(self.policy_learner.critic.state_dict(), log_dir / "critic.pt")
        config = asdict(self.cfg)
        config["policy_type"] = "actor_critic" if isinstance(self.cfg.policy, ActorCriticPolicyLearnerCfg) else "bptt"
        (log_dir / "runner_cfg.json").write_text(json.dumps(config, indent=2))
        (log_dir / "task.json").write_text(
            json.dumps(
                {
                    "task": self.task_id,
                    "motion_file": self.motion_cmd.cfg.motion_file,
                },
                indent=2,
            )
        )
        if self.cfg.export_onnx:
            export_actor_as_onnx(
                self.policy_learner.actor,
                self.env,
                str(log_dir),
                self.cfg.run_name or self.task_id,
                self._representation.proprio_term_widths(self._num_actions),
            )
        if self.cfg.logger == "wandb":
            log_model_artifact(
                [
                    str(log_dir / name)
                    for name in ("world_model.pt", "actor.pt", "runner_cfg.json", "task.json", "env_cfg.yaml")
                ]
            )

    def _init_policy(self) -> None:
        actor = build_actor(self.cfg, self._wm, self.device)
        self._active_task_specs = [ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0]

        print("[INFO] Sim slot ranges:")
        for ts, (lo, hi) in zip(actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True):
            print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
        critic_input_dim = self._representation.rep_state_dim + self._num_goals + self._domain_params_dim
        critic = build_mlp(
            critic_input_dim,
            self.cfg.critic_hidden_dims,
            output_dim=1,
        ).to(self.device)

        policy_cfg = self.cfg.policy

        self.wm_env = WorldModelEnv(
            dynamics=self._dynamics,
            representation=self._representation,
            env=self.env,
            task_specs=self._active_task_specs,
            history_length=self.cfg.history_length,
            termination_softness=self.cfg.termination_softness,
        )
        if torch.cuda.is_available():
            self.wm_env.step = torch.compile(self.wm_env.step)
            self.wm_env.reset = torch.compile(self.wm_env.reset)

        self._configure_reset_sampling()

        if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
            self.policy_learner = ActorCriticPolicyLearner(actor, critic, self.wm_env, policy_cfg, device=self.device)
        else:
            self.policy_learner = BpttPolicyLearner(actor, self.wm_env, policy_cfg, device=self.device)

    def _build_sim_obs_td(
        self,
        rep_state: torch.Tensor,
        aux_state: torch.Tensor,
        sim_actor_obs: torch.Tensor,
        motion_times: torch.Tensor,
        domain_params: torch.Tensor,
    ) -> TensorDict:
        proprio = self.cfg.actor_obs == "proprio"
        sensor = self._representation.compute_actor_sensor(
            rep_state,
            domain_params,
            aux_state=aux_state,
            sim_actor_obs=sim_actor_obs if proprio else None,
            noisy=proprio,
        )
        goals = {
            ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state) for ts in self._active_task_specs
        }
        return build_actor_obs_td(goals, self._collection_history(sensor))

    def _configure_reset_sampling(self) -> None:
        self._sampler: ReturnSampler | None = None
        if self.cfg.sampling_mode != "return":
            return
        self._sampler = ReturnSampler(
            cfg=self.cfg.return_sampler,
            bin_count=self.motion_cmd.bin_count,
            frame_count=self.motion.time_step_total,
            num_envs=self.env.num_envs,
            max_step_reward=self.wm_env.max_step_reward,
            device=self.device,
        )

    def step(self) -> int:
        with torch.inference_mode():
            obs = self.env.obs_buf
            curr_states = obs["full_state"].to(self.device)
            sim_actor_obs = obs["actor"].to(self.device)

            # Pre-step frames; env.step() advances time_steps in place.
            motion_times = self.motion_cmd.time_steps.to(self.device).clone()

            rep_state = self._representation.represent(curr_states)
            aux_state = self._representation.extract_aux_state(curr_states)
            domain_params = obs["domain_params"].clone()
            actor_td = self._build_sim_obs_td(rep_state, aux_state, sim_actor_obs, motion_times, domain_params)

            actions = self.policy_learner.actor(actor_td)

            extra_fields = {"domain_params": domain_params}
            if self._stores_actor_obs:
                extra_fields["actor_obs"] = sim_actor_obs

            next_obs, rewards, dones, extras = self._step_and_store(
                actions,
                curr_states,
                actor_td=actor_td,
                extra_fields=extra_fields,
            )
            self._advance_sim_history(next_obs["actor"].to(self.device), dones)
            terminated = self.env.unwrapped.termination_manager.terminated
            self.logger.process_env_step(rewards, dones, extras)

            if self._sampler is not None:
                # A failure on a step that also times out counts as the time-out.
                manager = self.env.unwrapped.termination_manager
                truncated = manager.time_outs.to(self.device, torch.bool)
                clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
                weights = self._sampler.record(
                    motion_times,
                    rewards,
                    terminated.to(self.device, torch.bool) & ~truncated,
                    clip_end,
                    truncated & ~clip_end,
                )
                if weights is not None:
                    self.motion_cmd.set_sampling_distribution(weights)

        self._flush_normalization()
        return self.env.num_envs

    def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
        self.policy_learner.actor.train()
        for actor_td in actor_inputs:
            self.policy_learner.actor.update_normalization(actor_td)

    def run(self) -> None:
        log_dir = self._create_log_dir()
        if self.cfg.logger == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            with SummaryWriter(log_dir=str(log_dir), flush_secs=10) as writer:
                self._train(log_dir, writer)
        elif self.cfg.logger == "wandb":
            import wandb

            self._init_wandb(log_dir)
            try:
                self._train(log_dir)
            finally:
                wandb.finish()
        else:
            self._train(log_dir)

    def _train(self, log_dir: Path, writer: SummaryWriter | None = None) -> None:
        self.env.reset()
        self._seed_sim_history()

        print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

        should_train = Ratio(
            self.env.num_envs
            / self.cfg.wm.num_batches
            / self.cfg.wm.batch_size
            / self.cfg.wm.horizon
            * self.cfg.replay_ratio
        )

        num_collected_steps = 0
        start_time = time.time()
        wm_learn_time = 0.0
        policy_learn_time = 0.0
        loss_dict: dict[str, torch.Tensor] = {}
        log_count = 0

        for step in range(self.cfg.max_iterations):
            num_collected_steps += self.step()

            for _ in range(should_train(step)):
                if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
                    continue

                data = (
                    self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
                    for _ in range(self.cfg.wm.num_batches)
                )
                starts = (
                    sample_start(self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size)
                    for _ in range(self.cfg.policy.num_batches)
                )

                start_wm_time = time.time()
                wm_logs = self.world_model_learner.update(data)
                wm_learn_time += time.time() - start_wm_time

                start_policy_time = time.time()
                policy_logs = self.policy_learner.update(starts)
                policy_learn_time += time.time() - start_policy_time

                loss_dict.update(wm_logs)
                loss_dict.update(policy_logs)

            if step % self.cfg.log_interval == 0:
                elapsed_time = time.time() - start_time
                total_train_time = wm_learn_time + policy_learn_time
                collect_time = elapsed_time - total_train_time

                metrics = self.logger.log(
                    iteration=log_count,
                    total_iterations=self.cfg.max_iterations // self.cfg.log_interval,
                    collect_time=collect_time,
                    wm_learn_time=wm_learn_time,
                    policy_learn_time=policy_learn_time,
                    loss_dict=loss_dict,
                    num_collected_steps=num_collected_steps,
                )

                if writer is not None:
                    for key, value in metrics.items():
                        writer.add_scalar(key, value, global_step=step)
                elif self.cfg.logger == "wandb":
                    import wandb

                    wandb.log(metrics, step=log_count)

                log_count += 1
                start_time = time.time()
                wm_learn_time = 0
                policy_learn_time = 0
                num_collected_steps = 0

            if (step + 1) % self.cfg.save_interval == 0:
                self.save(log_dir)

        self.save(log_dir)
