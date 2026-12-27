# Contributing to Driftwise

Thanks for helping make Driftwise better! This guide covers the development setup, the
workflow every change follows, and the quality bar a pull request has to meet. By
participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

* [Ways to contribute](#ways-to-contribute)
* [Development setup](#development-setup)
* [Project layout](#project-layout)
* [Workflow: branch → commit → pull request](#workflow-branch--commit--pull-request)
* [Testing rules](#testing-rules)
* [Code style](#code-style)
* [Documentation and the handoff log](#documentation-and-the-handoff-log)
* [Releasing](#releasing)

## Ways to contribute

* **Report a bug** or **request a feature** with the issue forms.
* **Report a vulnerability privately** — see [SECURITY.md](SECURITY.md), never a public issue.
* **Improve the docs** — typos, unclear steps and missing screenshots are valuable fixes.
* **Pick up a task** from [`docs/ROADMAP.md`](docs/ROADMAP.md) (comment on the issue first so
  work is not duplicated).

## Development setup

### Prerequisites

| Tool | Version | Needed for |
|---|---|---|
| Docker Desktop (Windows/macOS) or Docker Engine + Compose v2 (Linux) | Compose 2.24+ | the full stack |
| Python | 3.11 or 3.12 | backend, no-Docker dev mode |
| Node.js | 22 (20.19+ works) | frontend |
| Git | any recent | — |
| [uv](https://docs.astral.sh/uv/) | optional | faster Python installs (used automatically when present) |

Check everything at once:

```bash
make doctor                     # macOS / Linux
```

```powershell
.\scripts\dev.ps1 doctor        # Windows PowerShell
```

Every command in this guide exists in three equivalent forms: `make <cmd>`,
`./scripts/dev.sh <cmd>` and `.\scripts\dev.ps1 <cmd>`. Run `make` or `.\scripts\dev.ps1 help`
for the list.

> **Windows:** if script execution is disabled, run once
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`. Clone with the default
> Git settings — `.gitattributes` keeps shell scripts LF and PowerShell scripts CRLF.

### Option A — full stack in Docker

```bash
make up          # build + start, waits until every service is healthy
make demo        # same, with demo models, history and live traffic
make mcp         # adds the MCP server for AI tools to the running stack
make smoke       # end-to-end check: health, login, models, prediction
make logs SERVICE=api
make down        # stop, keep data      ·   make clean   # stop and delete data (asks first)
```

For hot reload inside Docker, copy `docker-compose.override.example.yml` to
`docker-compose.override.yml` (git-ignored): the API reloads on every change under
`backend/src`, and a Vite dev server runs on <http://localhost:5173>.

### Option B — no Docker

```bash
make setup       # backend/.venv with backend[dev] + npm ci in frontend/
make dev         # API + in-process worker on :8000 (SQLite in .driftwise/) and Vite on :5173
make dev-demo    # the same, with the demo models, history and drift seeded on start
make dev-mock    # frontend only, against the in-browser mock API
```

Configuration is described in [`docs/configuration.md`](docs/configuration.md).

### Git hooks

[pre-commit](https://pre-commit.com/) runs the same lint checks as CI on the files you commit:

```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files      # optional: check the whole repository once
```

## Project layout

```text
backend/     Python package `driftwise` — ML core, FastAPI control plane, worker, CLI, tests
frontend/    React + TypeScript web console (Vite), unit/component tests, Playwright e2e
docker/      Dockerfiles, nginx templates, Postgres init, MLflow bucket init, Caddy overlay
scripts/     dev.sh / dev.ps1 (developer commands), smoke.sh / smoke.ps1
docs/        Guides, spec, roadmap, ADRs, handoff log
.github/     CI and release workflows, issue and PR templates, Dependabot
```

The interfaces between these parts are fixed in [`docs/design/SPEC.md`](docs/design/SPEC.md).
Architecture decisions are recorded in [`docs/adr/`](docs/adr/) — add an ADR (copy
`0000-template.md`) when you make a decision that is hard to reverse.

## Workflow: branch → commit → pull request

### Branches

* `master` is always releasable and protected by CI.
* Create a short-lived branch per change, named after its type:
  `feat/drift-alerts`, `fix/predict-409`, `docs/setup-windows`, `ci/cache-npm`.
* Keep pull requests focused — one feature or fix, reviewable in under 30 minutes. Stack
  dependent branches rather than mixing concerns.

### Commits — Conventional Commits

Every commit message follows [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional scope>): <imperative summary, ≤ 72 characters>

<body: what changed and why, wrapped at 72 columns; roadmap IDs>

Tests:
- <exact command> -> <result, e.g. "212 passed, coverage 91%">
```

| Type | Use for | Scope examples |
|---|---|---|
| `feat` | new user-facing behaviour | `api`, `core`, `web`, `worker`, `cli` |
| `fix` | bug fixes | same |
| `docs` | documentation only | — |
| `test` | tests only | `api`, `web`, `e2e` |
| `refactor` | code change without behaviour change | any |
| `perf` | performance improvements | any |
| `build` | Docker, compose, dependencies, packaging | `docker`, `compose`, `deps` |
| `ci` | GitHub Actions | — |
| `chore` | tooling and housekeeping | `scripts` |

Breaking changes add `!` after the type (`feat(api)!: …`) and a `BREAKING CHANGE:` footer.

### Pull requests

1. Rebase on the latest `master` and make sure `make lint test test-infra` passes locally.
2. Open the PR and fill in the template: summary, before/after (screenshots for UI changes in
   both themes), how, the tests you ran and the docs you updated.
3. CI must be green: backend (Python 3.11 and 3.12 on SQLite, 3.12 on Postgres), frontend
   (including the production-bundle check), e2e, **security** (`pip-audit`, `bandit`,
   `npm audit --omit=dev`), infra lint, Docker builds and the compose smoke test (bash and
   PowerShell smoke scripts against the real demo stack). A new advisory without a fix may be
   ignored in the `security` job only with a comment giving the reason and when to drop it.
4. Address review comments with new commits; they are squashed or rebased on merge.

## Testing rules

These rules are not optional — they are what keeps Driftwise shippable.

1. **Dry-run and test before every commit.** Run the linters, type checkers and the relevant
   test suites, and execute any script, CLI command or compose change you touched. Record the
   exact commands and results in the commit's `Tests:` section.
2. **Never commit failing tests**, and never skip, `xfail` or delete a test to get a green run.
   Fix the cause or ask for help in the PR.
3. **New behaviour comes with tests**: unit tests for logic, integration tests for API, database
   and MLflow interactions, component/page tests for UI, and an e2e test for new user journeys.
4. **Coverage never goes down.** Floors: backend ≥ 85 % (CI runs `pytest --cov-fail-under=85`),
   frontend ≥ 70 % lines of `src/` (thresholds in `frontend/vite.config.ts`).
5. Tests are deterministic: fixed seeds, no network, a fresh database per test, MSW fixtures for
   the frontend.

| What | Command |
|---|---|
| Backend lint + types | `make lint` (ruff check, ruff format --check, mypy + frontend checks) |
| Backend tests | `make test-backend` (`pytest -m "not integration"` for a quick unit-only run) |
| Python client | `make test-client` |
| Frontend tests | `make test-frontend` |
| End-to-end | `cd frontend && npm run test:e2e` |
| Compose files, scripts, workflows | `make test-infra` |
| Running stack | `make up && make smoke` |

## Code style

* **Python:** formatted and linted by Ruff (`backend/pyproject.toml`), fully typed and checked by
  mypy. `driftwise.core` must not import web or database code.
* **TypeScript/React:** strict TypeScript, ESLint and Prettier (`frontend/`). Accessible by
  default: keyboard navigation, visible focus, labels, AA contrast in both themes.
* **Shell/PowerShell:** every developer command exists for both shells; `shellcheck` clean;
  PowerShell scripts stay ASCII-only so Windows PowerShell 5.1 reads them correctly.
* **Cross-platform:** use `pathlib` in Python, never hard-code `/` or `\`, keep host paths out of
  compose files.
* **Secrets:** never commit real credentials. New settings get a safe development default, an
  entry in `.env.example` and a row in `docs/configuration.md`.
* **Dependencies:** backend dependencies are declared in `backend/pyproject.toml` and pinned in
  `backend/requirements.lock` / `requirements-dev.lock`; regenerate both whenever you change a
  dependency ([how](backend/README.md#dependency-lock-files)). The frontend uses
  `package-lock.json` (`npm install`, never edit it by hand).

## Documentation and the handoff log

* [`docs/STATUS.md`](docs/STATUS.md) shows every branch, the action list and how to go back to a
  working version. Update it in the commit that finishes a task.
* Update the docs **in the same commit** as the behaviour: `README.md`, the guides in `docs/`,
  `docs/configuration.md` for settings, `CHANGELOG.md` under *Unreleased* for user-visible
  changes.
* Add an entry to the **handoff log** ([`docs/HANDOFF.md`](docs/HANDOFF.md)) for every task:

  ```markdown
  ### <ID> — <title>  (<date>, branch `<branch>`)
  **What:** …   **Why:** …
  **Tests / dry run:** commands and results
  **Docs updated:** …
  **Next / caveats:** …
  ```

  The log is how the next contributor picks up where you stopped.

## Releasing

Maintainers cut releases from `master`:

1. Make sure `backend/src/driftwise/__init__.py` (`__version__`) and `frontend/package.json`
   (`version`) hold the new version, and move the *Unreleased* changelog entries under it.
2. Tag and push: `git tag -a v1.2.0 -m "Driftwise 1.2.0" && git push origin v1.2.0`.
3. The [release workflow](.github/workflows/release.yml) verifies the versions, publishes
   multi-arch images to GHCR and creates the GitHub release with generated notes.
