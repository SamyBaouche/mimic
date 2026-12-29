# Contributing to Mimic

Thanks for helping! Mimic is young, so real-world feedback is the most valuable contribution.

## Where to start

- [**Good first issues**](https://github.com/SamyBaouche/mimic/issues?q=is%3Aopen+label%3A%22good+first+issue%22):
  small, well-defined tasks (keyboard shortcuts, time left, pre-commit, French README...).
- [**Help wanted**](https://github.com/SamyBaouche/mimic/issues?q=is%3Aopen+label%3A%22help+wanted%22)
  and the [milestones](https://github.com/SamyBaouche/mimic/milestones) for what comes next.
- Comment on an issue before starting so two people do not work on the same thing.

## Other good first contributions

- **A site where Mimic fails**: open an issue with the steps, what you expected, and the
  `--debug` output (remove any personal data first).
- **New sandbox perturbations** in `sandbox/app.py` (a new kind of flakiness the agent should
  survive), with a test.
- **New actions** (checkbox, radio, keyboard, upload) in `src/mimic/agent.py`.

## Development setup

```bash
uv sync                       # add --extra matcher for the PyTorch matcher
uv run playwright install chromium
uv run mimic doctor
uv run pytest -q
```

Tests run on a throwaway SQLite file and never touch your learned skills. Storage tests also
run on a `mimic_test` Postgres database when `DATABASE_URL=postgresql://...` is set
(`docker compose --profile postgres up -d db`). Tests that need a browser skip themselves cleanly when unavailable.

## Before opening a pull request

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
```

- One feature or fix per pull request, with a test that fails without your change.
- Keep inference local: no new dependency on a hosted model API.
- If you change behaviour the agent depends on (locators, healing, risk features),
  include before/after numbers from `mimic.run` or `mimic.riskml evaluate`.

## Ground rules

Be kind, be specific, and never include real personal or financial data in issues,
recordings or test fixtures.
