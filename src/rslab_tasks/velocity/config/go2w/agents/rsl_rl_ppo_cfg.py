# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from rslab_tasks.velocity.mdp.symmetry import go2w

from .rsl_rl_aux_cfg import CSECfg, CTSCfg, RMACfg


@configclass
class ActorCfg(RslRlMLPModelCfg):
    class_name = "rslab_rl.rsl_rl.models.actor:Actor"
    history_length: int = 5
    input_branches: dict = {}
    cse: CSECfg = CSECfg()
    rma: RMACfg = RMACfg()
    cts: CTSCfg = CTSCfg()


@configclass
class Go2WPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    experiment_name = "go2w_rough"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=1.0,
            data_augmentation_func=go2w.compute_symmetric_states,
        ),
    )


@configclass
class Go2WRoughPPORunnerCfg(Go2WPPORunnerCfg):
    # All modules off: blind history PPO baseline with a privileged critic.
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = ActorCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )

    def __post_init__(self):
        super().__post_init__()

        # Keep the shared PPO settings; only select the auxiliary training implementation.
        self.algorithm.class_name = "rslab_rl.rsl_rl.algorithms.ppo:PPO"


@configclass
class Go2WFlatPPORunnerCfg(Go2WPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 300
        self.experiment_name = "go2w_flat"
        self.actor.hidden_dims = [128, 128, 128]
        self.critic.hidden_dims = [128, 128, 128]
