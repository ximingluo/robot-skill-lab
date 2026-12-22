---
name: mujoco-replay
description: Replay trained robot-skill-lab policies in native MuJoCo. Use for interactive keyboard or gamepad control, headless policy comparisons, and joint or contact diagnostics.
---

# MuJoCo Replay

Open the interactive viewer by default. For measurements and checkpoint comparisons,
run the same task headlessly with matched initial states, terrain, and commands.

## Adapt the training task

Use the selected run's configuration and training source to write a temporary `run.py`.
Keep task-specific behavior in a [Replay](scripts/mujoco_replay/replay.py) subclass.

Load the [policy](scripts/mujoco_replay/policy.py) from a training run. Omit `iteration`
to select the latest checkpoint.

```python
from mujoco_replay import Policy, load_run

env_cfg, agent_cfg, checkpoint = load_run(run_dir, iteration)
policy = Policy(checkpoint, agent_cfg, obs_shapes, num_actions)
```

- Match the training observation order, scaling, history, and previous action.
- Load the robot's MJCF from `src/rslab/assets/robots/<robot>/mjcf/` with
  [load_robot](scripts/mujoco_replay/robot.py). Match the task's terrain, physics timestep, and control interval.
- Map actions to joint targets in training order. Apply the task's scales, offsets, and limits.
- For multiple starting poses, set `num_scenes` and implement `reset_scene(scene)`.
  The viewer pauses when `is_done()` returns true. Check it after each headless step.

## Obstacle courses

Use the bundled MJCF scenes for repeatable obstacle tests. Both include the ground
and run along +X. Each course has five stages centered at Y = 0.

| Scene | Step height or pit depth | Geometry |
| --- | --- | --- |
| [stairs.xml](assets/stairs.xml) | 10, 15, 20, 25, 30 cm | Six steps up and six down, 30 cm treads |
| [pits.xml](assets/pits.xml) | 0.50, 0.75, 1.00, 1.25, 1.50 m | Five square pits with level rims |

Stairs are 4 m wide with a 2 m landing at the top and 2 m of level ground between
flights. Start 1 m before the first step.

Each pit has a 4 m × 4 m floor. Start at the center of the floor, facing +X.
The rims share a common elevation at Z = 0, with 2 m of flat ground between pits.

Pass `scene_path="stairs.xml"` or `scene_path="pits.xml"` to `load_robot`.
Set `num_scenes = 5` and use the same start sites for interactive and headless runs.
In `reset_scene(scene)`, add the site position to the robot's initial root position
with zero yaw. For a free base starting at the origin in XY, use

```python
start = self.model.site(f"start_{scene}")
self.data.qpos[:3] = start.pos + (0.0, 0.0, standing_height)
```

Read the step height or pit depth in meters from `start.user[0]`. Use Z/T to switch stages in the viewer.

## Run

Call `reset()` before [interactive playback](scripts/mujoco_replay/viewer/window.py)
or stepping the simulation. Launch from the repository root with `work` set to the
temporary directory.

```bash
export PYTHONPATH="$PWD/.agents/skills/mujoco-replay/scripts${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync python "$work/run.py"
```
