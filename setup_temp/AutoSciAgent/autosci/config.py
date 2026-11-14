"""Central configuration.

All tunable values (API keys, sandbox limits, retry counts) live here and are
read from environment variables / the ``.env`` file. Other modules call
``get_settings()`` instead of reading ``os.environ`` themselves.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:  # python-dotenv is listed in requirements.txt but we don't crash without it
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable settings object (frozen = nobody can change it by accident)."""

    # --- Gemini ---
    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_temperature: float = 0.2

    # --- Docker sandbox ---
    sandbox_image: str = "autosci-sandbox:latest"
    sandbox_timeout_seconds: int = 60
    sandbox_memory_limit: str = "512m"
    sandbox_cpu_limit: float = 1.0       # number of CPUs the container may use
    sandbox_pids_limit: int = 64         # max processes/threads (stops fork bombs)
    sandbox_tmpfs_size: str = "64m"      # size of the only writable folder (/tmp)
    sandbox_user: str = "1000:1000"      # non-root uid:gid (matches the Dockerfile)

    # --- Experiment runner ---
    max_code_attempts: int = 3           # generate -> validate -> run -> fix loops
    max_code_chars: int = 20_000         # reject absurdly long generated scripts
    max_output_chars: int = 20_000       # truncate stdout/stderr stored in results

    # --- Paths ---
    output_dir: Path = PROJECT_ROOT / "outputs"
    sandbox_dir: Path = PROJECT_ROOT / "sandbox"


def load_settings() -> Settings:
    """Build a Settings object from the current environment."""
    return Settings(
        google_api_key=_env_str("GOOGLE_API_KEY", ""),
        gemini_model=_env_str("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_temperature=_env_float("GEMINI_TEMPERATURE", 0.2),
        sandbox_image=_env_str("SANDBOX_IMAGE", "autosci-sandbox:latest"),
        sandbox_timeout_seconds=_env_int("SANDBOX_TIMEOUT_SECONDS", 60),
        sandbox_memory_limit=_env_str("SANDBOX_MEMORY_LIMIT", "512m"),
        sandbox_cpu_limit=_env_float("SANDBOX_CPU_LIMIT", 1.0),
        sandbox_pids_limit=_env_int("SANDBOX_PIDS_LIMIT", 64),
        sandbox_tmpfs_size=_env_str("SANDBOX_TMPFS_SIZE", "64m"),
        max_code_attempts=_env_int("MAX_CODE_ATTEMPTS", 3),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the (cached) global settings."""
    return load_settings()
