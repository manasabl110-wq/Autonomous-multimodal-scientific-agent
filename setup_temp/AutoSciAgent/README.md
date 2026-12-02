# AutoSciAgent – Autonomous Multimodal Scientific Discovery Agent

AutoSciAgent automates the research loop: **topic → papers → literature summary → hypotheses →
generated test code → validation → Docker sandbox execution → statistical evaluation → report → dashboard.**

The repository includes Member 1's literature retrieval and processing components, Member 2's
evidence-grounded literature-to-hypothesis workflow, and Member 3's code generation and
execution module. Member 4's evaluation remains a separate team responsibility.

| Member | Area | Package |
|---|---|---|
| 1 | Literature Retrieval and RAG | `autosci/literature/` |
| 2 | AI Agents and Hypothesis Generation | `autosci/agents/` (implemented) |
| **3** | **Code Generation and Execution** | **`autosci/code_execution/` (implemented)** |
| 4 | Evaluation, Dashboard and Integration | `autosci/evaluation/`, `autosci/dashboard/` (starter page) |

---

## Project structure

```
AutoSciAgent/
├── autosci/
│   ├── literature/                  # Member 1 retrieval, chunking, vectors, interface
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
│   ├── agents/                       # Member 2 review, hypothesis, graph workflow
│   ├── evaluation/                  # Member 4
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

## Open in VS Code

```bash
code AutoSciAgent        # or: File > Open Folder...
```

1. Accept the prompt to install the **recommended extensions** (Python, Pylance, Docker, Black).
2. `Ctrl+Shift+P` > **Python: Create Environment** > Venv > tick `requirements.txt`.
   (On Windows the interpreter is `.venv\Scripts\python.exe`; use
   **Python: Select Interpreter** if VS Code does not pick it up.)
3. Copy `.env.example` to `.env` and add your Gemini key.
4. **Terminal > Run Task...** > *Build sandbox image* (Docker Desktop must be running).
5. Press **F5** and choose **Member 3 demo (offline, no API key)**.

| Where | What you get |
|---|---|
| Run and Debug (F5) | offline demo, Gemini demo, security probes, Streamlit, pytest |
| Terminal > Run Task | install requirements, build image, run tests, start dashboard |
| Testing sidebar | the pytest tests are discovered automatically |

## Try it

```bash
# No API key needed - uses a fixed t-test template, but still runs in Docker
python scripts/run_member3_demo.py --offline

# Member 2 offline demo (synthetic mock paper; no API key or Docker required)
python scripts/run_member2_demo.py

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

## Member 2: literature review and hypotheses

`autosci.agents.ResearchCoordinator` accepts the research topic and a list of paper records
from Member 1 (or local fixtures). It does not retrieve papers. Each record uses `paper_id`,
optional metadata, `abstract`, and `text_chunks` (strings or `{source_id, text}` objects).
The coordinator reviews the supplied corpus, validates evidence IDs, generates candidates,
deterministically ranks them, and returns `list[autosci.models.Hypothesis]`. Insufficient
evidence produces an empty list; inspect `coordinator.last_response` or use `run_detailed()`
for status and review details. Model errors are raised with a sanitized message.

```python
from autosci.agents import ResearchCoordinator
from autosci.code_execution import ExperimentRunner

coordinator = ResearchCoordinator()
hypotheses = coordinator.run_research(topic, papers)
runner = ExperimentRunner()
# Execution is intentionally explicit and downstream:
records = [runner.run_hypothesis(hypothesis) for hypothesis in hypotheses]
```

By default, Gemini is initialized lazily from `GOOGLE_API_KEY`, `GEMINI_MODEL`, and
`GEMINI_TEMPERATURE` in the existing project settings. Offline tests inject mock model
responses. Ranking is a transparent heuristic, not scientific validation; novelty remains
provisional, and the LLM's evidence interpretations require human review.

## Member 1: literature retrieval

The package provides explicit stages for arXiv search, PDF download/text extraction,
cleaning/chunking, local embeddings, ChromaDB indexing, semantic retrieval, and evidence
export. Importing the package does not initialize models or open a database. The embedding
model and Chroma collection are loaded only when embedding/search/store functions are called.
arXiv results are identified by their canonical paper IDs and retained with chunk metadata.

Convert retrieved evidence for Member 2 as follows:

```python
from autosci.agents import ResearchCoordinator
from autosci.literature import get_research_evidence, retrieval_to_research_papers

evidence = get_research_evidence("research query")
papers = retrieval_to_research_papers(evidence)
hypotheses = ResearchCoordinator().run_research("research topic", papers)
```

The adapter groups chunks by paper and maps chunk IDs to source IDs. Retrieval distance is
preserved as metadata only; it is not evidence that a claim is supported. Downloaded PDFs,
embeddings, and Chroma data are stored under the application `data/` directory, which is
ignored by Git. Scanned PDFs require OCR, which is not included.

Batch processors report per-file outcomes and continue after a file-level failure.
`generate_embeddings()` returns those per-file outcomes (rather than an aggregate
chunk count). `download_papers()` returns downloaded paths and raises download errors;
`generate_answer()` returns the answer and propagates retrieval/API errors; and
`export_research()` writes a timestamped export and returns its path. No in-repository
callers depend on the older output or error-handling behavior.

Run the Member 2 offline demo and all tests from the project root:

```bash
python scripts/run_member2_demo.py
pytest
```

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
