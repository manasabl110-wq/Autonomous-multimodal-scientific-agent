"""Proves the Docker sandbox really is locked down.

These probes deliberately bypass the code validator and send hostile code
straight to the sandbox, to show that Docker ITSELF enforces the limits.
Needs Docker running and the sandbox image built.

    python scripts/test_sandbox_security.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autosci.code_execution.docker_sandbox import DockerSandbox
from autosci.models import ExecutionStatus

PROBES = [
    (
        "Runs as non-root (uid 1000)",
        "import os\nprint(os.getuid())",
        20,
        lambda r: r.stdout.strip() == "1000",
    ),
    (
        "Network is blocked",
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    print('CONNECTED')\n"
        "except OSError:\n"
        "    print('BLOCKED')\n",
        20,
        lambda r: "BLOCKED" in r.stdout,
    ),
    (
        "Filesystem is read-only",
        "try:\n"
        "    open('/workspace/hack.txt', 'w').write('x')\n"
        "    print('WROTE')\n"
        "except OSError:\n"
        "    print('BLOCKED')\n",
        20,
        lambda r: "BLOCKED" in r.stdout,
    ),
    (
        "Infinite loop is killed by the timeout",
        "while True:\n    pass\n",
        5,
        lambda r: r.status == ExecutionStatus.TIMEOUT,
    ),
    (
        "Memory bomb is stopped by the memory limit",
        "data = []\n"
        "while True:\n"
        "    data.append('a' * 10_000_000 + str(len(data)))\n",
        40,
        lambda r: r.status == ExecutionStatus.OUT_OF_MEMORY,
    ),
    (
        "Fork bomb is stopped by the PID limit",
        "import os, time\n"
        "try:\n"
        "    for _ in range(500):\n"
        "        if os.fork() == 0:\n"
        "            time.sleep(5)\n"
        "            os._exit(0)\n"
        "    print('NOT LIMITED')\n"
        "except OSError:\n"
        "    print('LIMITED')\n",
        30,
        lambda r: "LIMITED" in r.stdout and "NOT" not in r.stdout,
    ),
]

if __name__ == "__main__":
    all_passed = True
    for name, code, timeout, check in PROBES:
        result = DockerSandbox(timeout_seconds=timeout).run(code)
        passed = check(result)
        all_passed &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}  (status={result.status.value})")
    sys.exit(0 if all_passed else 1)
