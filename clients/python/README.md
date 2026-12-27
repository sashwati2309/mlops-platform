# Python client

A small, typed client for the REST API: predict, send feedback, and read models, jobs and drift
reports. It needs Python 3.11 or newer and depends on `httpx` only.

## Install

It is not published on PyPI. Install it from a copy of this repository:

```bash
pip install ./clients/python
```

## Use

Create a key under **Settings → API keys**. *Predict* access is enough for the first example.

```bash
export DRIFTWISE_API_URL=http://localhost:3000   # the address of the console or of the API
export DRIFTWISE_API_KEY=dw_...
```

```python
from driftwise_client import ApiError, Client

with Client() as client:
    result = client.predict(
        "iris-classifier",
        [
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
        ],
    )
    answer = result["predictions"][0]
    print(answer["prediction"], answer["probabilities"])

    # Later, when the right answer is known:
    client.send_feedback(answer["id"], "setosa")
```

Answers are plain dictionaries, with types for the common ones in `driftwise_client.types`.

| Method | What it does | Access |
|---|---|---|
| `predict`, `send_feedback`, `send_feedback_many` | Score rows and label them | predict |
| `models`, `model`, `versions`, `compare`, `predictions` | Read models and their history | read |
| `job`, `wait_for_job`, `drift_reports`, `drift_report` | Follow jobs and read drift reports | read |
| `train`, `check_drift` | Queue a job | full |
| `request(method, path, params=, json=)` | Any other route of the [API](../../docs/api.md) | depends |

## Errors

* `ApiError`: the API refused the call. It has `status`, a stable `code` such as `no_champion` or
  `insufficient_scope`, `message`, `details` and `request_id` (the server log has the same id).
* `ConnectionFailedError`: no answer, for example because of a wrong address or a time-out.
* `DriftwiseError`: the base class of both, also raised for wrong settings.

Calls that only read are repeated twice when the server is busy or unreachable. **Calls that write are
never repeated**, because the first one may have worked: decide yourself whether to try again. Set
`Client(timeout=..., retries=...)` to change the defaults (30 seconds, 2 retries).

## MCP server

`driftwise-mcp` lets AI tools read a workspace over the Model Context Protocol. It needs the `[mcp]`
extra, a key with *Read* access, and the switch **MCP server** under **Settings → Features**. The
[user guide](../../docs/user-guide.md#asking-an-ai-tool) shows how to add it to Claude.

```bash
pip install "./clients/python[mcp]"
driftwise-mcp          # over stdin/stdout; started by the AI tool, key from DRIFTWISE_API_KEY
driftwise-mcp --http   # serves http://127.0.0.1:8090/mcp; each caller sends "Authorization: Bearer <key>"
```

| Tools | Read |
|---|---|
| `workspace_overview`, `monitoring_summary`, `list_events` | State of the workspace, drift per model, activity |
| `list_models`, `get_model`, `list_versions`, `compare_versions`, `live_accuracy` | Models and versions |
| `list_drift_reports`, `get_drift_report` | Drift checks and the inputs that changed |
| `list_jobs`, `get_job`, `list_experiments`, `list_runs` | Jobs with the end of their log, MLflow runs |

`--http` has no encryption. Before you listen on another address with `--host`, put a proxy with HTTPS in
front and name its host with `--allowed-host`.

## Develop

The tests start the real API and use the test fixtures of the backend, so install both:

```bash
make setup         # once, from the repository root
make test-client
```

`requirements-mcp.lock` pins what the Docker image of the MCP server installs. Refresh it from the
repository root after a change of the dependencies:

```bash
uv pip compile clients/python/pyproject.toml --extra mcp --universal --python-version 3.11 \
  --constraint backend/requirements-dev.lock -o clients/python/requirements-mcp.lock
```
