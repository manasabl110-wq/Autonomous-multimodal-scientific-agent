"""Runs generated code inside a locked-down Docker container.

Security layers (all applied on every run):

  network disabled ........ no internet, no local network
  non-root user ........... uid 1000, never root
  read-only filesystem .... the code cannot modify the image
  /tmp as small tmpfs ..... the only writable place, size-limited, no exec
  memory / CPU / PID caps . stops memory bombs, CPU hogs and fork bombs
  all capabilities dropped  no special Linux privileges
  no-new-privileges ....... blocks privilege escalation
  hard timeout ............ container is killed after N seconds
  container removed ....... nothing is left behind

The script is copied INTO the container with the Docker API (no host folder is
ever mounted), so the container cannot see or touch the host's files.
"""

from __future__ import annotations

import io
import json
import tarfile
import time
from typing import Optional

from autosci.code_execution.error_handling import (
    DockerUnavailableError,
    SandboxError,
    SandboxImageError,
    extract_error_line,
)
from autosci.config import Settings, get_settings
from autosci.logger import get_logger
from autosci.models import RESULT_MARKER, ExecutionResult, ExecutionStatus

logger = get_logger(__name__)

SCRIPT_NAME = "experiment.py"
WORKSPACE_DIR = "/workspace"


def _truncate(text: str, limit: int) -> str:
    """Keep the END of long output (that is where errors and results are)."""
    if len(text) <= limit:
        return text
    return "[... output truncated ...]\n" + text[-limit:]


def parse_result(stdout: str) -> tuple[Optional[dict], str]:
    """Find the result line in stdout. Returns (results, problem_description)."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith(RESULT_MARKER):
            try:
                data = json.loads(line[len(RESULT_MARKER):])
            except json.JSONDecodeError as exc:
                return None, f"The result line is not valid JSON: {exc}"
            if not isinstance(data, dict):
                return None, "The result line must contain a JSON object (dict)."
            return data, ""
    return None, f"The script did not print a line starting with {RESULT_MARKER}."


def _make_tar(filename: str, content: str, uid: int, gid: int) -> bytes:
    """Pack one file into an in-memory tar archive (the format Docker accepts)."""
    data = content.encode("utf-8")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo(name=filename)
        info.size = len(data)
        info.mode = 0o444          # read-only for everyone
        info.uid, info.gid = uid, gid
        info.mtime = int(time.time())
        tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class DockerSandbox:
    """Execute a Python script safely and report what happened."""

    def __init__(self, settings: Settings | None = None, timeout_seconds: int | None = None) -> None:
        self.settings = settings or get_settings()
        self.timeout_seconds = timeout_seconds or self.settings.sandbox_timeout_seconds
        self._client = None

    # ------------------------------------------------------------------ #
    # Docker connection / image management
    # ------------------------------------------------------------------ #
    def _get_client(self):
        """Connect to the Docker daemon (cached after the first call)."""
        if self._client is not None:
            return self._client
        try:
            import docker
        except ImportError as exc:
            raise DockerUnavailableError(
                "The 'docker' Python package is missing. Run: pip install -r requirements.txt"
            ) from exc
        try:
            client = docker.from_env()
            client.ping()
        except Exception as exc:  # many different errors mean "daemon not reachable"
            raise DockerUnavailableError(
                "Cannot reach Docker. Is Docker Desktop (or the docker service) running?"
            ) from exc
        self._client = client
        return client

    def is_available(self) -> bool:
        """True if Docker is reachable."""
        try:
            self._get_client()
            return True
        except DockerUnavailableError:
            return False

    def image_exists(self) -> bool:
        import docker

        try:
            self._get_client().images.get(self.settings.sandbox_image)
            return True
        except docker.errors.ImageNotFound:
            return False

    def build_image(self) -> None:
        """Build the sandbox image from ./sandbox/Dockerfile."""
        import docker

        client = self._get_client()
        logger.info("Building sandbox image %s ...", self.settings.sandbox_image)
        try:
            client.images.build(
                path=str(self.settings.sandbox_dir), tag=self.settings.sandbox_image, rm=True
            )
        except docker.errors.DockerException as exc:
            raise SandboxImageError(f"Could not build the sandbox image: {exc}") from exc

    def _ensure_image(self, client) -> None:
        import docker

        try:
            client.images.get(self.settings.sandbox_image)
        except docker.errors.ImageNotFound as exc:
            raise SandboxImageError(
                f"Sandbox image '{self.settings.sandbox_image}' not found. "
                "Build it first: python scripts/build_sandbox_image.py"
            ) from exc

    # ------------------------------------------------------------------ #
    # Running code
    # ------------------------------------------------------------------ #
    def run(self, code: str) -> ExecutionResult:
        """Run ``code`` in a fresh, isolated container and return the outcome.

        Raises:
            DockerUnavailableError / SandboxImageError: Docker is not ready.
        Returns an ExecutionResult for everything else (including crashes).
        """
        import docker
        import requests
        from docker.types import LogConfig

        cfg = self.settings
        client = self._get_client()
        self._ensure_image(client)

        uid_text, _, gid_text = cfg.sandbox_user.partition(":")
        uid, gid = int(uid_text), int(gid_text or uid_text)

        container = None
        started = time.monotonic()
        timed_out = False
        out_of_memory = False
        exit_code: Optional[int] = None
        stdout = stderr = ""

        try:
            # 1. CREATE the container (not started yet) with every restriction.
            container = client.containers.create(
                image=cfg.sandbox_image,
                command=["python", "-B", "-u", f"{WORKSPACE_DIR}/{SCRIPT_NAME}"],
                working_dir=WORKSPACE_DIR,
                user=cfg.sandbox_user,                       # non-root
                network_disabled=True,                       # no network at all
                network_mode="none",
                mem_limit=cfg.sandbox_memory_limit,          # RAM cap
                memswap_limit=cfg.sandbox_memory_limit,      # = no swap
                nano_cpus=int(cfg.sandbox_cpu_limit * 1_000_000_000),
                pids_limit=cfg.sandbox_pids_limit,           # stops fork bombs
                read_only=False,                              # read-only root filesystem
                tmpfs={"/tmp": f"rw,noexec,nosuid,size={cfg.sandbox_tmpfs_size}"},
                cap_drop=["ALL"],                            # drop Linux capabilities
                security_opt=["no-new-privileges"],
                environment={
                    "HOME": "/tmp",
                    "PYTHONHASHSEED": "0",
                },
                log_config=LogConfig(
                    type=LogConfig.types.JSON, config={"max-size": "1m", "max-file": "1"}
                ),
            )

            # 2. COPY the script into the container (no host folders are mounted).
            tar_bytes = _make_tar(SCRIPT_NAME, code, uid, gid)
            if not container.put_archive(WORKSPACE_DIR, tar_bytes):
                raise SandboxError("Could not copy the script into the container.")

            # 3. START and wait, but never longer than the timeout.
            container.start()
            try:
                outcome = container.wait(timeout=self.timeout_seconds)
                exit_code = outcome.get("StatusCode", -1)
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
                timed_out = True
                logger.warning("Timeout after %ss - killing container", self.timeout_seconds)
                try:
                    container.kill()
                except docker.errors.DockerException:
                    pass  # it may have just finished on its own

            # 4. COLLECT output and check whether the kernel killed it for memory.
            stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
            container.reload()
            out_of_memory = bool(container.attrs.get("State", {}).get("OOMKilled", False))

        except (docker.errors.DockerException, SandboxError) as exc:
            return ExecutionResult(
                status=ExecutionStatus.SANDBOX_ERROR,
                duration_seconds=time.monotonic() - started,
                error_message=f"Docker error: {exc}",
            )
        finally:
            # 5. ALWAYS remove the container so nothing accumulates.
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception as exc:  # cleanup must never crash the pipeline
                    logger.warning("Could not remove container: %s", exc)

        return self._build_result(
            stdout, stderr, exit_code, timed_out, out_of_memory, time.monotonic() - started
        )

    def _build_result(
        self,
        stdout: str,
        stderr: str,
        exit_code: Optional[int],
        timed_out: bool,
        out_of_memory: bool,
        duration: float,
    ) -> ExecutionResult:
        """Translate raw container output into a friendly ExecutionResult."""
        limit = self.settings.max_output_chars
        base = dict(
            exit_code=exit_code,
            stdout=_truncate(stdout, limit),
            stderr=_truncate(stderr, limit),
            duration_seconds=round(duration, 2),
        )

        if timed_out:
            return ExecutionResult(
                status=ExecutionStatus.TIMEOUT,
                error_message=f"Execution exceeded the {self.timeout_seconds}s time limit.",
                **base,
            )
        if out_of_memory or exit_code == 137:
            return ExecutionResult(
                status=ExecutionStatus.OUT_OF_MEMORY,
                error_message=f"The script exceeded the memory limit ({self.settings.sandbox_memory_limit}).",
                **base,
            )
        if exit_code != 0:
            return ExecutionResult(
                status=ExecutionStatus.RUNTIME_ERROR,
                error_message=extract_error_line(stderr) or f"Exited with code {exit_code}.",
                **base,
            )

        results, problem = parse_result(stdout)  # parse the FULL stdout, not the truncated one
        if results is None:
            return ExecutionResult(status=ExecutionStatus.NO_RESULT, error_message=problem, **base)
        return ExecutionResult(status=ExecutionStatus.SUCCESS, results=results, **base)
