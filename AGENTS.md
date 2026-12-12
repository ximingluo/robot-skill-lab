# Repository Guidelines

## Project Structure & Module Organization

This Python 3.12 project separates task definitions from reinforcement learning extensions.
`src/rslab/` contains:

- `tasks/`: environments, shared MDP terms, robot configurations, and Gym registrations.
  Current velocity tasks use manager-based environments and RSL-RL training configurations.
- `assets/`: robot configurations, local model files, and upstream licenses. When adding
  robots, keep the runtime exports and their corresponding type stubs consistent.

`src/rslab_rl/` contains extensions to RSL-RL, organized under `rsl_rl/`:

- `algorithms/`: PPO extensions and the two-stage RMA training algorithm.
- `models/`: actor and critic models, CSE/RMA/CTS auxiliary networks, and the AME terrain encoder.
- `modules/`: reusable MLP, CNN, and temporal convolution building blocks.

Configuration and environment tests live in `tests/`. `scripts/list_envs.py` wraps the Isaac Lab CLI.
For development workflows and usage instructions, refer to `docs/commands.md`.

## Train & Play Commands

Run from the repository root. Training generally needs only the RL library and task:

```bash
uv run isaaclab train \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2W
```

For play, add the Newton visualizer and use 32 environments:

```bash
uv run isaaclab play \
    --rl_library rsl_rl \
    --task RobotSkillLab-Velocity-Rough-UnitreeGo2W \
    --viz newton \
    --num_envs 32
```

Replace the task ID as needed. Use `--rl_library` to select the training framework.

## Coding Style & Naming Conventions

- Consult the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) first for Python
  style decisions. Apply the project-specific Ruff and Isaac Lab conventions below.
- Use established industry terminology for class, function, and variable names. Briefly inspect the relevant
  libraries' directory structure and naming conventions, and align with them.
- Use the density of the logic to decide where comments belong and how much detail they need. Explain a framework
  convention, assumption, or design choice when a reader would otherwise need to consult upstream documentation
  or reconstruct the reasoning. Let straightforward code speak for itself, regardless of block length.
- Follow Ruff's 120-character line limit.
- Prefer explicit code and minimal abstractions.
- Follow Isaac Lab source conventions for all naming, comments, file organization, and architectural structure.
- Keep copied Isaac Lab code, comments, and configuration layout close to upstream.
- Preserve original copyright notices.

## Testing Guidelines

Verify each change thoroughly with relevant existing tests and temporary checks for
numerical accuracy, behavior changes, or performance. Report what you verified and
any gaps. Evaluate policy behavior separately from environment smoke tests.

Keep permanent tests few and easy to maintain. Add them only for stable behavior or
recurring bugs, after explaining the need and obtaining human approval. Test observable
outcomes without duplicating implementation details or pinning tuning parameters.
Use `test_*.py` files and `test_*` functions.

## Commit & Pull Request Guidelines

Use `feat:`, `docs:`, or `chore:` prefixes followed by concise Chinese commit summaries.
PR descriptions should explain the affected tasks, changes made, and validation performed.

Normally, let `insert-license` add copyright notices using `.github/LICENSE_HEADER.txt`.
For unchanged upstream imports, skip this hook with `SKIP=insert-license git commit ...`.
Review any hook edits and stage them again before retrying the commit. Use `--all-files`
only when you intend to apply hooks across the repository, including unchanged files.
