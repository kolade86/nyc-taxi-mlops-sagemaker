"""Read a Terraform output from terraform/environments/dev.

Shared by ingest_data.py and check_processed.py.

The terraform binary is resolved the way a shell would: TERRAFORM_BIN if
set, otherwise the first "terraform" on PATH. On Windows this matters:
subprocess.run(["terraform", ...]) goes through CreateProcess, which looks
in C:\\Windows\\System32 *before* PATH, so a stray old terraform.exe there wins
over the one your shell runs. An old binary then fails with "Backend
configuration block has changed" because it does not know use_lockfile.
Passing an absolute path avoids that.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TF_DIR = REPO_ROOT / "terraform" / "environments" / "dev"


def terraform_bin() -> str | None:
    """Absolute path of the terraform binary to use, or None if not found."""
    configured = os.environ.get("TERRAFORM_BIN")
    if configured:
        return shutil.which(configured) or configured
    return shutil.which("terraform")


def _version(binary: str) -> str:
    try:
        out = subprocess.run([binary, "version"], capture_output=True, text=True, timeout=30)
        return out.stdout.splitlines()[0] if out.stdout else out.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unknown ({exc})"


def terraform_output(name: str) -> str:
    """terraform output -raw <name>, or exit with a message that says which
    binary was used and how to get round it."""
    binary = terraform_bin()
    if binary is None:
        sys.exit(
            "terraform not found on PATH. Set TERRAFORM_BIN to its full path, "
            "or pass --bucket."
        )
    cmd = [binary, f"-chdir={TF_DIR}", "output", "-no-color", "-raw", name]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = (getattr(exc, "stderr", "") or str(exc)).strip()
        sys.exit(
            f"Could not read '{name}' from terraform output.\n"
            f"  terraform binary: {binary}\n"
            f"  version:          {_version(binary)}\n"
            f"{detail}\n"
            "If that is not the terraform you use (this repo needs >= 1.16.0), set "
            "TERRAFORM_BIN to the right one. Otherwise run terraform apply first, "
            "or pass --bucket."
        )
    return result.stdout.strip()
