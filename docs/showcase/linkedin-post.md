# LinkedIn post drafts

> **DRAFT — for the owner only.** These are drafts to edit and post yourself if and when you
> choose. Nothing here has been or will be posted by anyone else. Check every number against the
> latest test run before publishing, and replace the placeholders in brackets.

**Suggested media** (pick one per post):

* `docs/assets/demo.webp` — a 33-second animated tour of the console (drift report →
  prediction → promote a challenger); best for the story post. LinkedIn plays videos reliably but
  not animated WebP, so post it as an MP4: after `npm run demo:record` in `frontend/`, convert the raw
  recording with
  `ffmpeg -i test-results/demo-tour.webm -vf "setpts=PTS/1.55,scale=1280:-2" -c:v libx264 -pix_fmt yuv420p demo.mp4`.
* `docs/assets/hero-dark.png` — the console overview; best first image of a carousel.
* A carousel of 4–6 screenshots from `docs/assets/screenshots/`: `overview-dark.png`,
  `drift-report-dark.png`, `job-detail-dark.png` (promotion decision), `compare-dark.png`,
  `playground-mobile-dark.png`.
* The architecture diagram from the README (screenshot of the rendered Mermaid diagram).

LinkedIn shows about the first 200 characters before "…see more", so each draft opens with the hook.

---

## Draft 1 — the story (conversational)

> My ML model was quietly getting worse, and my "MLOps pipeline" had no idea.
>
> A while ago I built a small MLOps side project: train a model, track it in MLflow, promote it,
> serve it. It worked… until I looked closer. "Retraining on drift" retrained on the *original*
> dataset, so it never learned anything new. Every prediction opened an MLflow run. And the
> service crashed if no model was in production.
>
> So I rebuilt it into a product: **Driftwise**, a self-healing MLOps platform.
>
> 🔁 It logs every prediction and collects the true labels when they arrive
> 📈 Scheduled drift checks compare live traffic with the training data (KS, PSI, Jensen–Shannon)
> 🧠 On drift, it retrains on the new *production* data
> 🚦 A promotion gate compares the new model with the current one on the same test data — only real improvements go live
> ⏪ One click rolls back
>
> In the automated test of that loop, the old model was right ~56 % of the time on drifted
> traffic; the retrained one ~96 %.
>
> Under the hood: FastAPI, MLflow 3 (aliases instead of the deprecated stages), scikit-learn,
> PostgreSQL, a React + TypeScript console, Docker Compose — and nearly 1,000 automated tests.
>
> It runs locally with one command. Code and docs: [link to the repository]
>
> What's the first thing you check when a model in production starts to slip?
>
> #MLOps #MachineLearning #Python #FastAPI #React #DataScience

**Media:** the demo tour as an MP4 (see *Suggested media*).

---

## Draft 2 — the engineering deep-dive (technical)

> Three design decisions behind Driftwise, my self-healing MLOps platform 🧵
>
> **1. A fair promotion gate.** A retrained model is evaluated on a test split that now contains
> fresh production data. Comparing that with the champion's metrics from months ago is apples to
> oranges — so Driftwise re-scores the champion on the candidate's own hold-out before deciding.
> And winning on accuracy is not enough: guardrail metrics (log loss, ROC AUC) must not get
> worse, so a more accurate but badly overconfident model stays out of production.
>
> **2. No message broker.** Jobs (training, drift checks, retrain pipelines) live in a database
> table. Workers claim them with an atomic conditional UPDATE, which works on both SQLite (dev
> mode) and PostgreSQL, is race-tested with concurrent workers, and makes every job an auditable
> row with live logs.
>
> **3. Drift you can act on.** Per-feature PSI, KS and Jensen–Shannon — but KS alone flags
> meaningless shifts on large windows, so a feature only counts as drifted by KS if PSI also
> moves. A cooldown stops a persisting shift from retraining on every check.
>
> The rest: MLflow 3 aliases (champion / challenger / previous) for one-click rollback, a FastAPI
> control plane with RBAC and hashed API keys, a React 19 + TypeScript console, Prometheus
> metrics, and CI that boots the full Docker stack and smoke-tests it.
>
> 702 backend tests at 97 % coverage, 250 frontend tests, 123 Playwright end-to-end tests.
>
> Repository with architecture docs and ADRs: [link]
>
> #MLOps #SoftwareEngineering #Python #SystemDesign #MLflow

**Media:** carousel — `hero-dark.png`, `drift-report-dark.png`, `job-detail-dark.png`, architecture diagram.

---

## Draft 3 — short and visual (launch-style)

> Meet **Driftwise** 👋 — MLOps that heals itself.
>
> It notices when production data drifts, retrains on what it learned in production, and only
> ships the new model if it's actually better. One-click rollback, full audit trail, dark mode
> included 🌙
>
> Python · FastAPI · MLflow 3 · React · TypeScript · PostgreSQL · Docker
>
> `make demo` and it's running on your laptop. [link]
>
> #MLOps #MachineLearning #BuildInPublic

**Media:** `hero-dark.png` or `overview-mobile-dark.png` + `playground-mobile-dark.png` side by side.

---

## Tips

* Upload the demo video (the MP4 export of the tour) directly instead of linking to it, so it plays in the feed.
* Put the repository link in the post or the first comment, and add the project with the hero
  image to your profile's *Featured* section.
* Make sure the repository README, screenshots and demo tour are on the default branch before
  posting — that is where people will click.
* The screenshots and the tour come from the console's built-in demo data (mock mode); say
  "demo data" if a caption needs it.
* Don't call the project open source until a licence has been chosen and a `LICENSE` file is in
  the repository.
