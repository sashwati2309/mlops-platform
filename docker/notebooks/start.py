"""Start JupyterLab for the Driftwise notebooks profile, never without a token or password.

Environment:
  DRIFTWISE_NOTEBOOK_TOKEN      token for the address (empty: a random one, printed in the log)
  DRIFTWISE_NOTEBOOK_PASSWORD   password for the sign-in page instead of a token (optional)
  DRIFTWISE_NOTEBOOK_HOSTNAMES  extra host names it answers to, comma-separated (behind a proxy)

JupyterLab would run without any sign-in when it gets an empty token, so this script decides.
The examples in /opt/driftwise/examples are copied into the work folder once; later changes there
are yours and are never overwritten.
"""

from __future__ import annotations

import os
import secrets
import shutil
import sys
from pathlib import Path

EXAMPLES = Path("/opt/driftwise/examples")
WORK = Path(os.environ.get("DRIFTWISE_NOTEBOOK_DIR", "/home/driftwise/work"))
PORT = 8888


def copy_examples() -> None:
    target = WORK / "examples"
    if EXAMPLES.is_dir() and not target.exists():
        shutil.copytree(EXAMPLES, target)
        print(f"Copied the example notebooks to {target}", flush=True)


def arguments() -> list[str]:
    args = [
        "jupyter",
        "lab",
        "--ip=0.0.0.0",
        f"--port={PORT}",
        "--no-browser",
        f"--ServerApp.root_dir={WORK}",
    ]
    hostnames = [h.strip() for h in os.environ.get("DRIFTWISE_NOTEBOOK_HOSTNAMES", "").split(",")]
    hostnames = [h for h in hostnames if h]
    if hostnames:
        listed = ", ".join(repr(h) for h in ["localhost", *hostnames])
        args.append(f"--ServerApp.local_hostnames=[{listed}]")

    password = os.environ.get("DRIFTWISE_NOTEBOOK_PASSWORD", "")
    token = os.environ.get("DRIFTWISE_NOTEBOOK_TOKEN", "").strip()
    if password:
        from jupyter_server.auth import passwd

        args.append(f"--PasswordIdentityProvider.hashed_password={passwd(password)}")
        # With a password and no token, the sign-in page asks for the password.
        args.append(f"--IdentityProvider.token={token}")
    else:
        if not token:
            token = secrets.token_urlsafe(32)
            print(
                "DRIFTWISE_NOTEBOOK_TOKEN is not set: this start uses a random token.\n"
                f"Open http://127.0.0.1:{PORT}/lab?token={token}",
                flush=True,
            )
        args.append(f"--IdentityProvider.token={token}")
    return args


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    copy_examples()
    args = arguments()
    os.execvp(args[0], args)  # noqa: S606 - fixed program, arguments built above


if __name__ == "__main__":
    sys.exit(main())
