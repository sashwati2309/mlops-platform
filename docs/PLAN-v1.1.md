# Plan: Driftwise 1.1 — see it, call it, talk to it

How each part of version 1.1 is meant to work. What is done, what is next and which branch holds what
is on one page: [`STATUS.md`](STATUS.md). **Start there.**

**The aim** (owner, 2026-12-27): grow Driftwise into a full product over time. Everything below is
approved. Everything new can be switched off.

## X-01 Interface review and fixes

Found by opening every screen on the running demo at 1440 px (dark and light) and 390 px.

| # | Finding | Fix |
|---|---|---|
| 1 | The security policy blocks the inline theme script: an error on every page, and a flash of the wrong theme | Move the script to its own file |
| 2 | Every browser tab has the same title | Title per page |
| 3 | Phone: the version timeline shows one word per line, overlapping | Stack the card on phones |
| 4 | Phone: tables cut off their most important column | Fold secondary columns into the first cell |
| 5 | Phone: the active settings tab can be off screen; an action button wraps alone | Scroll it into view; tighter buttons |
| 6 | Compare opens empty | Preselect the champion and the newest other version |
| 7 | Latency legend shown twice | One legend |
| 8 | Experiments chart repeats the same date on its axis | Show times when the runs are close together |
| 10 | Overview: empty space under the traffic charts | Taller charts |
| 9 | Version page: a long parameter list leaves two half-empty cards | Lineage and trail share one column |

## Rule for everything new: it can be switched off

Built in X-02a and used by every later row. How to add a part:
[`frontend.md`](frontend.md#optional-parts-feature-switches).

* **Settings → Features** (admins) lists one switch per part, with a sentence on what it does.
* Off means: not in the menu or the command palette, its page says that it is off, and its API
  answers `403 feature_disabled`.
* A server setting `DRIFTWISE_FEATURES` (for example `mcp=off,live=on`) wins over the switch and locks it.
* Defaults: parts that stay inside Driftwise are on; parts that open a door or send data out
  (MCP, notebooks, AI) are off.
* The core has no switch: models, jobs, monitoring, datasets, activity, sign-in.

## X-02 System map and Live page

* **System map** (`/map`): data → training → approval → serving → monitoring → retraining, plus the
  parts underneath (database, MLflow, worker). Every box shows live state and opens its screen. A
  model picker switches from the whole fleet to one model. It is also readable as a list, for phones
  and screen readers.
* **Live** (`/live`): requests per second, latency, share of labelled answers that were right,
  a prediction feed, events and running jobs.
* **How it updates:** `GET /api/v1/live` polled every 2 seconds, and paused while the tab is hidden.
  Not WebSockets: polling works behind every proxy, with API keys, with several API processes, and
  in the static demo. To be recorded as ADR 0007.

## X-03 Calling Driftwise from outside

* API keys get an **access level**: `read` (look only), `predict` (read, predict, send feedback) and
  `full` (the owner's role, as today), and an optional **expiry date**. Existing keys stay `full`.
* A small **Python client** in `clients/python`, tested against the real API.
* A **Connect** page: address, key, and copy-ready code for curl, Python, JavaScript and Claude.

## X-04 MCP server

* A `driftwise-mcp` command in the client package. It talks to the REST API with an API key, so roles,
  limits and the audit log apply. No direct database access.
* **Read-only first**: overview, models, versions, compare, drift reports, jobs and logs, live
  numbers, activity. Ready-made prompts: "why is this model drifting?", "daily report".
* Runs locally for Claude Code and Claude Desktop, and over HTTP as an optional compose profile.
* Claude on the web needs a public HTTPS address and is not part of this plan.

## X-05 Demo story

A button that sends drifted traffic and runs a check, so that a viewer can follow detection,
retraining, approval and recovery on the map. Only for editors, and clearly marked as simulated.

## X-06 JupyterLab

There is none today. The console covers operating models; a notebook covers exploring data and
trying new ideas. So: an **optional** compose profile, off by default.

* `make notebooks` starts JupyterLab with the Python client, MLflow and scikit-learn ready to use.
* Configurable: on or off, port, password, address (`DRIFTWISE_NOTEBOOK_URL`). When the address is set, the console
  shows a link and "Open in notebook" snippets on datasets and models; otherwise nothing.
* Three example notebooks: explore a drift report, try a model and log it to MLflow, call the API.
* It opens in its own tab. It is not embedded in the console, because JupyterLab can run any code: it
  must not share the console's sign-in, and must not be reachable from the internet by default.

## X-07 AI connection, insights and assistant

* **Tools.** The assistant answers from read-only functions with the same scope as the MCP server
  (X-04). They run inside the API with the rights of the person who asks.
* **Settings → AI** (admins): provider, address, model, key, test button, monthly token limit.
  Insights and the assistant each have their own switch under Settings → Features.
* **Providers** (owner's choice, 2026-12-27):

  | Choice | Connects with |
  |---|---|
  | Claude (Anthropic) | API key |
  | OpenAI (ChatGPT) | API key |
  | Gemini (Google AI) | API key |
  | Vertex AI (Google Cloud) | `service.json` upload, project and region |
  | OpenAI-compatible: vLLM, Ollama, LM Studio, gateways | Address, model, optional key |

* **Insights:** short notes next to charts and tables. Rule-based notes work with no AI connected
  and are labelled as such; the AI version gets the same numbers and must not invent others.
* **Assistant:** a side panel with streamed answers, chat history per user (delete and rename), and
  links to the data it used. Read-only.
* **Safety:** off by default. Keys and the `service.json` are encrypted at rest and never
  returned by the API. The page
  says what is sent; raw prediction rows are not sent unless an admin allows it. Text that comes
  from data (names, notes, logs) is treated as data, not as instructions.

## X-08 and X-09 Ideas taken from Databricks

| Idea there | Here |
|---|---|
| Lineage in Unity Catalog | Dataset → run → version → predictions → drift report, on the system map |
| Data quality monitoring | Missing values, types and ranges checked against the reference before training |
| AutoML | One job that trains every algorithm and compares them |
| Traffic split in model serving | The challenger scores live requests in the background; the gate can use the result |
| Time travel in Delta tables | Dataset versions — later |
| Spark, SQL warehouse, feature store | Not planned: far beyond a self-hosted tool of this size |

## X-10 Ideas taken from SageMaker

| Idea there | Here |
|---|---|
| Model Cards | A one-page summary per version: purpose, data, scores, limits, approval; can be exported |
| Clarify | "Why this prediction?" in the Playground: how much each input mattered |
| Batch transform | Upload a CSV and download it with predictions |
| Model quality monitoring | Alert or retrain when live accuracy falls, not only when inputs drift |
| Automatic model tuning | Several settings per algorithm; joined with "try all algorithms" (X-08) |
| Shadow tests | The same feature as X-09 |
| Ground Truth | A queue of uncertain predictions to label — later |
| Autoscaling endpoints, marketplace | Not planned: cloud infrastructure |
