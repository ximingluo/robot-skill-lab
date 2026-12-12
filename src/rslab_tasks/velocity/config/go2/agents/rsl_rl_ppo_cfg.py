# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 PPO presets with optional auxiliary networks on the rough-terrain task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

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
class UnitreeGo2PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Shared model dimensions and PPO hyperparameters for Go2 tasks."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "unitree_go2_rough"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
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
    )


@configclass
class UnitreeGo2RoughPPORunnerCfg(UnitreeGo2PPORunnerCfg):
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
class UnitreeGo2FlatPPORunnerCfg(UnitreeGo2PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 300
        self.experiment_name = "unitree_go2_flat"
        self.actor.hidden_dims = [128, 128, 128]
        self.critic.hidden_dims = [128, 128, 128]
