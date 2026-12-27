# Project status: start here

One page that says where the work is, what to do next and how to go back. It is updated in every
branch, so **the newest branch has the true version** of this page.

* What each part should do: [`PLAN-v1.1.md`](PLAN-v1.1.md)
* What was done, decided and tested, step by step: [`HANDOFF.md`](HANDOFF.md)

## Continue from here

1. Find the newest branch, the one with the highest number, and read this page **there**:

   ```bash
   git ls-remote origin 'refs/heads/release/[0-9]*' | sort -t/ -k4 -V | tail -1
   ```

   The 1.1 rows after `release/15` are stacked on `duet/<number>-…` branches (each contains the
   ones before it); look there too until they are renamed:

   ```bash
   git ls-remote origin 'refs/heads/duet/[0-9]*' | sort -t/ -k4 -V | tail -1
   ```

2. Take the first row in [the action list](#action-list) that is not ✅. Read its section in the plan
   and the last entries of the handoff log.
3. Start a new branch from the newest one, with the next number: `release/<next number>-short-name`.
4. Work, test, update this page, push, and open nothing else for that row.

Starting a new assistant session? This sentence is enough: *"Continue the project: read
`docs/STATUS.md` on the highest-numbered `release/` branch and go on with the action list."*

## Branches

Every branch contains everything before it. Each one passed the whole test list before it was
pushed, so **each is also a safe point to go back to**. A pushed branch is never changed again.

| Order | Branch | Adds | Database version | State |
|---|---|---|---|---|
| 0 | `master` | The old project | — | Not touched until the owner merges |
| 1 | `release/v1.0-candidate` | **Version 1.0**, complete ([PR 12](https://github.com/sashwati2309/mlops-platform/pull/12)) | 0006 | Ready for the owner's test |
| 2 | `release/11-ux-polish` | Interface fixes, this page and the plan for 1.1 | 0006 | ✅ tested |
| 3 | `release/12-switches` | Feature switches; stepping the database back | 0007 | ✅ tested |
| 4 | `release/13-map-live` | System map and Live page | 0007 | ✅ tested |
| 5 | `release/14-connect-mcp` | API keys with limited access, Python client, Connect page, MCP server | 0008 | ✅ tested |
| 6 | `release/15-model-insight` | Model cards, "why this prediction?", batch predictions | 0009 | ✅ tested |
| 7 | `duet/16-ai` | AI connection, insights and assistant | 0010 | ✅ tested |
| 8 | `duet/17-accuracy-alerts` | Alerts or retrains when live accuracy falls | 0011 | ✅ tested |
| 9 | `duet/18-lineage-tuning` | Lineage, data checks before training, "try all algorithms" | 0012 | ✅ tested |
| 10 | `duet/19-demo-notebooks` | "Simulate drift" demo story, JupyterLab workspace | 0012 | ✅ tested |
| 11 | `duet/20-shadow` | Shadow tests of a challenger before approval | 0013 | ✅ tested |
| 12 | `duet/21-guide` | Full user guide with 1.1 screenshots; alert groups for every event, Helm encryption key, notebooks lock | 0013 | ✅ tested |

**Old branches.** `polish/*`, `duet/*`, `wip/*`, `release/resume` and `release/04` to `release/10` are
the steps that led to version 1.0. Their work is in `release/v1.0-candidate`; do not build on them.
They can be deleted after the owner merged PR 12, which also makes PRs 1 to 11 obsolete.

## Action list

✅ done and pushed · 🔨 in progress · ⬜ not started

| # | ID | Work | Feature switch | Status | Branch |
|---|---|---|---|---|---|
| 1 | X-01 | Interface review and fixes, desktop and phone | — | ✅ | `release/11-ux-polish` |
| 2 | X-02a | Feature switches: Settings → Features, `DRIFTWISE_FEATURES` | — | ✅ | `release/12-switches` |
| 3 | X-02b | System map and Live page | `system_map`, `live` | ✅ | `release/13-map-live` |
| 4 | X-03 | Limited API keys with expiry, Python client, Connect page | `connect` | ✅ | `release/14-connect-mcp` |
| 5 | X-04 | MCP server, read-only | `mcp` (off) | ✅ | `release/14-connect-mcp` |
| 6 | X-05 | "Simulate drift" button, demo script | `simulate_drift` | ✅ | `duet/19-demo-notebooks` |
| 7 | X-10a | Model cards, "why this prediction?" | `model_cards`, `explanations` | ✅ | `release/15-model-insight` |
| 8 | X-07 | AI connection, insights, assistant with chat history | `ai_insights`, `ai_assistant` (off) | ✅ | `duet/16-ai` |
| 9 | X-08 | Lineage, data checks, "try all algorithms" with tuning | `lineage`, `data_checks`, `tuning` | ✅ | `duet/18-lineage-tuning` |
| 10 | X-10b | Alert or retrain when live accuracy falls | `accuracy_alerts` | ✅ | `duet/17-accuracy-alerts` |
| 11 | X-10c | Batch predictions from a CSV | `batch_scoring` | ✅ | `release/15-model-insight` |
| 12 | X-06 | JupyterLab workspace, optional | `notebooks` (off) | ✅ | `duet/19-demo-notebooks` |
| 13 | X-09 | Shadow testing of a challenger before approval | `shadow` | ✅ | `duet/20-shadow` |
| 14 | X-11 | Full user guide: how to use it, and every feature | — | ✅ | `duet/21-guide` |

Later, not in 1.1: MCP actions (train, promote) with confirmation; a public address for Claude on
the web; dataset versions; a labelling queue. Not planned: Spark, a feature store, autoscaling.

🔨 without a branch name means that the work exists only in the running session. If that session is
gone and no branch with it was pushed, start the row again from its section in the plan.

## Going back to a working version

Use the smallest step that solves the problem.

1. **One part misbehaves:** switch it off under Settings → Features (from `release/12` on). No
   deployment, nothing is lost.
2. **One change was wrong:** `git revert <commit>` on a new branch. Each part is one or a few commits.
3. **Return to an earlier branch:** check it out and start it again. If its *Database version* in the
   table is lower than the current one, the older code cannot open the newer database. Do one of these
   first:
   * restore the backup from before the upgrade ([deployment guide](deployment.md#upgrading)), which is
     the safest way; or
   * step the database back **with the newer version still checked out**, from `release/12` on. Data that
     only the newer version knows is lost:

     ```bash
     docker compose stop api worker
     docker compose run --rm api migrate --to 0006 --yes
     ```

## Rules that prevent double work

* One row, one branch, one owner at a time. Mark the row 🔨 when you start and ✅ with the branch
  name in the same commit that finishes it.
* Push only to a new branch, and only after the whole list in [`testing.md`](testing.md) passed on
  exactly that code. No force-push, no commits on a pushed branch, no merge without the owner.
* Push each part when it is done instead of collecting several: what is not pushed can be lost.
* Open decisions belong to the owner: the licence, the product name ("Driftwise" is a placeholder),
  how to present AI help, and when to merge into `master`.
