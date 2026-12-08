"""Native G1 SuperMimic task registrations."""

import gymnasium as gym

for representation, env_cfg, agent_cfg in (
    ("GenCoord", "G1SuperMimicEnvCfg", "G1SuperMimicRunnerCfg"),
    ("MaxCoord", "G1SuperMimicMaxCoordEnvCfg", "G1SuperMimicMaxCoordRunnerCfg"),
):
    gym.register(
        id=f"RobotSkillLab-SuperMimic-{representation}-G1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.supermimic_env_cfg:{env_cfg}",
            "supermimic_cfg_entry_point": f"{__name__}.agents.supermimic_cfg:{agent_cfg}",
        },
    )
