# AutoSciAgent – Autonomous Multimodal Scientific Discovery Agent

AutoSciAgent automates the research loop: **topic → papers → literature summary → hypotheses →
generated test code → validation → Docker sandbox execution → statistical evaluation → report → dashboard.**

This repository currently contains the full **Member 3 – Code Generation and Execution** module
(implemented and unit-tested logic) plus clearly marked placeholders for Members 1, 2 and 4.

| Member | Area | Package |
|---|---|---|
| 1 | Literature Review and RAG | `autosci/literature/` (placeholder) |
| 2 | AI Agents and Hypothesis Generation | `autosci/agents/` (placeholder) |
| **3** | **Code Generation and Execution** | **`autosci/code_execution/` (implemented)** |
| 4 | Evaluation, Dashboard and Integration | `autosci/evaluation/`, `autosci/dashboard/` (starter page) |

---

## Project structure

```
AutoSciAgent/
├── autosci/
│   ├── config.py                  # settings read from .env
│   ├── models.py                  # shared data classes (the team "contract")
│   ├── logger.py
│   ├── code_execution/            # ★ MEMBER 3
│   │   ├── prompts.py             #   Gemini prompt templates
│   │   ├── code_generator.py      #   Gemini code generation (+ offline template)
│   │   ├── code_validator.py      #   static AST safety checks
│   │   ├── docker_sandbox.py      #   locked-down Docker execution
│   │   ├── experiment_runner.py   #   generate → validate → run → self-repair loop
│   │   └── error_handling.py      #   exceptions, error classification, LLM feedback
│   ├── literature/  agents/  evaluation/   # other members
│   └── dashboard/app.py           # Streamlit page to try Member 3's pipeline
├── sandbox/
│   ├── Dockerfile                 # non-root image with numpy/pandas/scipy/sklearn
│   └── requirements.txt
├── scripts/
│   ├── build_sandbox_image.py
│   ├── run_member3_demo.py
│   └── test_sandbox_security.py   # proves the sandbox restrictions work
├── tests/                         # unit tests (no Docker / API key needed)
├── requirements.txt  .env.example  .gitignore  pytest.ini
```

## Setup

```bash
# 1. Python 3.11 virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configuration
cp .env.example .env               # Windows: copy .env.example .env
#    then put your Gemini key in .env  (GOOGLE_API_KEY=...)

# 3. Build the sandbox image (Docker must be running)
python scripts/build_sandbox_image.py
```

## Try it

```bash
# No API key needed - uses a fixed t-test template, but still runs in Docker
python scripts/run_member3_demo.py --offline

# Real pipeline with Gemini
python scripts/run_member3_demo.py --hypothesis "Drug A lowers blood pressure more than placebo."

# Streamlit test page
streamlit run autosci/dashboard/app.py

# Unit tests (fast, no Docker)
pytest

# Prove the sandbox is locked down (needs Docker)
python scripts/test_sandbox_security.py
```

Use it from code (e.g. from Member 2's LangGraph node):

```python
from autosci.code_execution import ExperimentRunner
from autosci.models import Hypothesis

runner = ExperimentRunner()
record = runner.run_hypothesis(Hypothesis(id="H1", statement="A > B", variables=["A", "B"]))
print(record.status, record.final_results)
```

## How Member 3's pipeline works

```
Hypothesis ──► CodeGenerator (Gemini) ──► CodeValidator (AST) ──► DockerSandbox ──► ExecutionResult
                    ▲                          │ rejected                │ failed
                    └──── error feedback ◄─────┴─────────────────────────┘   (max 3 attempts)
```

1. **Generate** – Gemini writes one script that simulates suitable data and runs a statistical test.
2. **Validate** – the script is parsed (never run) and rejected if it imports non-allowed modules,
   uses `eval/exec/open/getattr…`, calls file/network helpers (`read_csv`, `np.load`, `savefig`…),
   touches `__dunder__` internals, or lacks the result line.
3. **Execute** – only validated code reaches Docker.
4. **Self-repair** – validation errors, crashes, timeouts and out-of-memory kills are turned into
   short feedback messages and sent back to Gemini for a corrected script.
   Docker/infrastructure failures are **not** retried (the experiment is marked `aborted`).

## Security model

Validation is a *first* line of defence; **Docker is the real boundary**. Static checks can never be
perfect, so generated code is never run on the host.

| Protection | How it is enforced (`docker_sandbox.py`) |
|---|---|
| No network | `network_disabled=True`, `network_mode="none"` |
| Non-root | `user="1000:1000"` (also set in the Dockerfile) |
| Resource limits | `mem_limit` + `memswap_limit` (no swap), `nano_cpus`, `pids_limit` |
| Timeout | `container.wait(timeout=…)` then `kill()` |
| Read-only filesystem | `read_only=True`; only `/tmp` is writable (size-limited tmpfs, `noexec`) |
| No privileges | `cap_drop=["ALL"]`, `no-new-privileges` |
| No host access | script is copied in via the Docker API; **no host folders are mounted** |
| Output flood | log size capped (1 MB) and output truncated |
| Cleanup | container is always removed (`finally`) |

Limits are configurable in `.env` (`SANDBOX_TIMEOUT_SECONDS`, `SANDBOX_MEMORY_LIMIT`, …).

## Integration contract

**Input (from Member 2)** – `autosci.models.Hypothesis`:
`id, statement, rationale, variables, expected_outcome, test_plan`
(use `Hypothesis.from_dict(d)` to build one from a dict).

**Output (to Member 4)** – `ExperimentRecord` (`record.to_dict()`, also saved to
`outputs/experiments/<hypothesis_id>/record.json` together with every `attempt_N.py`):

```json
{
  "status": "success | validation_failed | execution_failed | aborted",
  "final_results": {
    "hypothesis_id": "H1",
    "test_name": "Welch two-sample t-test",
    "statistic": 3.2, "p_value": 0.001, "effect_size": 0.31, "sample_size": 400,
    "supports_hypothesis": true,
    "metrics": {"control_mean": 50.1, "treatment_mean": 53.0},
    "summary": "One-sentence conclusion."
  },
  "attempts": [{"attempt": 1, "code": "...", "validation": {...}, "execution": {...}}]
}
```

`final_results` is `null` unless `status == "success"`.

## Design notes and limitations

* Experiments use **synthetic data generated inside the script** (no network, no files). To test on
  real data, pass a small inline dataset through the `dataset_hint` argument, or extend the sandbox
  to receive a data file via `put_archive` (do not mount host folders).
* Results come back through stdout (one JSON line). Plots/files are not exported; add a
  `get_archive` step on a writable volume if Member 4 needs images.
* Allowed libraries are listed in `code_validator.ALLOWED_MODULES` **and** installed in
  `sandbox/requirements.txt` – change both together.

## Troubleshooting

| Message | Fix |
|---|---|
| `Cannot reach Docker` | Start Docker Desktop / the docker service |
| `Sandbox image … not found` | `python scripts/build_sandbox_image.py` |
| `GOOGLE_API_KEY is not set` | Fill in `.env`, or use `--offline` |
| `PermissionError` on Docker socket (Linux) | Add your user to the `docker` group, then re-login |
