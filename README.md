# AutoSciAgent – Autonomous Multimodal Scientific Discovery Agent

AutoSciAgent is a research automation prototype designed to support the scientific discovery workflow:

**Research topic → Paper retrieval → Literature review → Hypothesis generation → Code generation → Validation → Docker sandbox execution → Statistical evaluation → Reports and dashboard**

The project integrates literature retrieval, AI-agent workflows, secure experiment execution, statistical evaluation, and a Streamlit dashboard.

## Project Modules

| Member | Responsibility | Main package |
|---|---|---|
| Member 1 | Literature Review and Retrieval-Augmented Generation | `autosci/literature/` |
| Member 2 | AI Agents and Hypothesis Generation | `autosci/agents/` |
| Member 3 | Code Generation and Secure Execution | `autosci/code_execution/` |
| Member 4 | Evaluation, Dashboard and Integration | `autosci/evaluation/`, `autosci/dashboard/` |

## Main Features

- Research paper retrieval using arXiv.
- Literature retrieval and paper ranking utilities.
- AI-assisted literature review and hypothesis generation workflows.
- Experiment code generation and static code validation.
- Isolated Docker-based experiment execution.
- Statistical evaluation of experiment results.
- Experiment history and report generation.
- Streamlit dashboard with the following sections:
  - Overview
  - Experiment Runner
  - History
  - Evaluation
  - Reports
  - Research Discovery

## Project Structure

```text
Autonomous-multimodal-scientific-agent/
├── autosci/
│   ├── agents/
│   │   ├── agent_memory.py
│   │   ├── hypothesis_generator.py
│   │   ├── literature_reviewer.py
│   │   ├── research_coordinator.py
│   │   ├── schemas.py
│   │   └── ...
│   ├── code_execution/
│   │   ├── code_generator.py
│   │   ├── code_validator.py
│   │   ├── docker_sandbox.py
│   │   └── experiment_runner.py
│   ├── dashboard/
│   │   ├── app.py
│   │   └── research_tab.py
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── report_generator.py
│   ├── literature/
│   │   ├── arxiv_fetcher.py
│   │   ├── ranking.py
│   │   └── ...
│   ├── config.py
│   ├── models.py
│   └── logger.py
├── sandbox/
├── scripts/
├── tests/
├── requirements.txt
├── .env.example
└── pytest.ini
```

## Requirements

- Python 3.12 recommended
- Docker Desktop or a working Docker Engine
- Git
- Dependencies listed in `requirements.txt`

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/manasabl110-wq/Autonomous-multimodal-scientific-agent.git
cd Autonomous-multimodal-scientific-agent
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Build the Docker sandbox image

Make sure Docker Desktop is running.

```bash
python scripts/build_sandbox_image.py
```

## Run the Dashboard

From the repository root:

```bash
python -m streamlit run autosci/dashboard/app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## Research Discovery

The Research Discovery section provides access to research-paper retrieval through arXiv.

The project also includes AI-assisted literature review and hypothesis-generation workflows. These require a configured Google Gemini API key.

**Important:** Gemini integration is optional. Without the API key, paper retrieval can still be used, but the Gemini-dependent review and hypothesis-generation features will not run.

To enable those features, configure `GOOGLE_API_KEY` in your local `.env` file using the format in `.env.example`. Never commit API keys or secrets.

## Experiment Execution

The code-execution module supports the following workflow:

1. Generate experiment code.
2. Validate generated code using static checks.
3. Execute validated code in an isolated Docker sandbox.
4. Capture execution results.
5. Retry eligible failures through the configured generation workflow.

The offline execution path can be used without a Gemini API key where supported by the experiment runner.

## Evaluation and Reporting

The evaluation module processes experiment results and provides statistical analysis.

The dashboard supports:
- Experiment result inspection
- Statistical evaluation
- Experiment history
- Report generation and downloads

Evaluation results should be interpreted in the context of the experiment design and dataset. Demonstration experiments may use synthetic data and should not be presented as real-world scientific findings.

## Security

The Docker sandbox is designed to reduce the risks of executing generated code.

Its protections include:
- Network isolation
- Non-root execution
- CPU and memory limits
- Execution timeouts
- Read-only filesystem restrictions
- Dropped Linux capabilities
- Restricted process count
- Container cleanup after execution

Static validation provides an additional safety layer; Docker isolation is the execution boundary.

## Run Tests

From the repository root:

```bash
python -m pytest -q
```

Compile-check the project:

```bash
python -m compileall -q autosci
```

The integrated project test suite has been verified with **29 passing tests**.

## Important Limitations

- Gemini-dependent literature review and hypothesis generation require an API key and are not available in the no-key configuration.
- Paper retrieval and AI-generated research analysis are separate capabilities.
- Demonstration experiments may use synthetic data.
- Statistical results depend on the quality of the experiment design and input data.
- This project is a research automation prototype, not a replacement for scientific peer review or experimental validation.

## Repository

GitHub: https://github.com/manasabl110-wq/Autonomous-multimodal-scientific-agent

