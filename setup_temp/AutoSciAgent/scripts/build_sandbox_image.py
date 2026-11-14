"""Build the Docker sandbox image (run once, or after editing sandbox/)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autosci.code_execution.docker_sandbox import DockerSandbox
from autosci.code_execution.error_handling import SandboxError

if __name__ == "__main__":
    try:
        DockerSandbox().build_image()
    except SandboxError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    print("Sandbox image built successfully.")
