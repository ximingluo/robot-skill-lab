# Repository Guidelines

## Project Structure & Module Organization

This Python 3.12 project uses a `src` layout. Code lives in `src/robot_skill_lab/`:

- `tasks/balance/`: manager-based tasks, with shared terms in `mdp/`.
- `tasks/balance_direct/` and `tasks/balance_marl_direct/`: direct single-agent and multi-agent environments.
- Each family's `config/cartpole/` contains robot-specific configuration, Gym registration, and `agents/` settings. Add robots as sibling configuration directories.
- `assets/`: asset configuration; place project-owned data under `assets/data/`.

Registration tests live in `tests/`; `scripts/list_envs.py` wraps the Isaac Lab CLI. See `docs/isaaclab/README.md` for detailed workflows.

## Build, Test, and Development Commands

Run commands from the repository root:

- `uv sync`: install locked dependencies and create `.venv`.
- `uv build`: build the package using `uv_build`.
- `uv run isaaclab --editor`: generate editor configuration.
- `uv run isaaclab list_envs --show_presets`: inspect registered environments and presets.
- `uv run pytest`: run the test suite.
- `uv run pre-commit run --all-files`: run Ruff, spelling, whitespace, and repository checks; hooks may modify files.

Tasks are scaffolds. Complete `MISSING` values and `NotImplementedError` functions before simulation or training. Once implemented, exercise a task with `uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16`.

## Coding Style & Naming Conventions

Use four-space indentation, snake_case functions/modules, and PascalCase classes such as `BalanceEnvCfg`. Prefer short, descriptive names and straightforward, explicit control flow. Avoid unnecessary abstraction.

Ruff targets Python 3.12 with a 120-character line limit and custom Isaac Lab import groups. Use `uv run ruff check .` and `uv run ruff format .`. Preserve BSD-3-Clause headers; refer to `.github/LICENSE_HEADER.txt`.

## Testing Guidelines

Use pytest files named `test_*.py` and functions named `test_*`. Update `tests/test_registration.py` when changing task IDs or entry points. Available markers are `unit`, `integration`, `smoke`, and `kitless`; apply them appropriately to new tests. Keep fixtures local and use public Isaac Lab APIs. No coverage threshold is configured. Report simulator validation separately from registration tests.

## Commit & Pull Request Guidelines

Recent commits use prefixes such as `docs:` and `chore:` with concise Chinese summaries. Follow that prefix-and-summary pattern. PRs should explain the change, affected tasks, validation commands and results, and any remaining scaffolding; link relevant issues.

## Configuration & Assets

Verify editable Isaac Lab paths in `[tool.uv.sources]` before installation. Commit dependency changes with `uv.lock`. Use Git LFS for USD assets as configured in `.gitattributes`.
