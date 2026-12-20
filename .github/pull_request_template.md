## Summary

<!-- What does this PR change, and why? Link the issue or roadmap task (e.g. P2-06). -->

Closes #

## Before / after

<!-- Screenshots or GIFs for UI changes (light and dark theme), example requests and
     responses for API changes, or command output for tooling changes. -->

| Before | After |
|---|---|
|  |  |

## How

<!-- Key implementation decisions, trade-offs and anything reviewers should look at first. -->

## Tests run

<!-- Paste the commands you ran and their results (pass counts, coverage). -->

- [ ] Backend: `make lint` and `make test-backend` (ruff, mypy, pytest with coverage)
- [ ] Frontend: `npm run lint`, `npm run typecheck`, `npm run test:coverage`, `npm run build`
- [ ] End-to-end: `npm run test:e2e` (UI changes)
- [ ] Stack: `make up` / `.\scripts\dev.ps1 up` then `make smoke` (Docker, compose or API changes)
- [ ] Infra: `make test-infra` (compose, scripts or workflow changes)
- [ ] New behaviour is covered by new or updated tests
- [ ] Every script, CLI or compose change was dry-run before committing

## Docs updated

- [ ] User-facing docs (`README.md`, `docs/*.md`) reflect the change
- [ ] `docs/configuration.md` lists any new or changed environment variable
- [ ] `CHANGELOG.md` has an entry under *Unreleased*
- [ ] Handoff log entry added (`docs/HANDOFF.md`)
- [ ] Not needed — no behaviour or interface change

## Checklist

- [ ] Commits follow [Conventional Commits](https://www.conventionalcommits.org/) and include a `Tests:` section
- [ ] No secrets, credentials or personal data in code, logs, fixtures or screenshots
- [ ] Windows parity considered (PowerShell script, paths, line endings)
