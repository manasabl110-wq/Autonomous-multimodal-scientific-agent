# Autonomous Multimodal Scientific Discovery Agent

An AI-powered research assistant that automates scientific discovery by retrieving research papers, reviewing literature, generating hypotheses, creating Python experiments, executing them in a secure sandbox, and evaluating results.

## Project Overview

The Autonomous Multimodal Scientific Discovery Agent is designed to support researchers by automating important stages of scientific research.

The system follows this workflow:

1. Accept a scientific research topic.
2. Retrieve relevant research papers.
3. Extract and analyze scientific literature.
4. Generate research hypotheses.
5. Generate Python experiment code.
6. Validate and execute code in a secure Docker sandbox.
7. Evaluate experimental results.
8. Generate a research report and dashboard.

## Main Features

- Scientific paper retrieval using arXiv and PubMed.
- PDF text extraction and literature analysis.
- Retrieval-Augmented Generation (RAG).
- AI-powered hypothesis generation.
- Automated Python experiment code generation.
- Python code validation.
- Secure Docker-based experiment execution.
- Experiment result evaluation.
- Interactive Streamlit dashboard.
- Automated research report generation.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| AI Model | Google Gemini API |
| Agent Framework | LangGraph / LangChain |
| Research Sources | arXiv / PubMed |
| PDF Processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Machine Learning | Scikit-learn |
| Code Execution | Docker |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Version Control | Git and GitHub |

## Project Structure

```text
AutoSciAgent/
│
├── .vscode/
│   ├── settings.json
│   ├── extensions.json
│   ├── launch.json
│   └── tasks.json
│
├── autosci/
│   ├── literature/
│   ├── agents/
│   ├── code_execution/
│   ├── evaluation/
│   └── dashboard/
│
├── scripts/
│   ├── run_member3_demo.py
│   ├── build_sandbox_image.py
│   └── test_sandbox_security.py
│
├── tests/
│
├── data/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | Literature Review and RAG |
| Member 2 | AI Agents and Hypothesis Generation |
| Member 3 | Code Generation and Secure Execution |
| Member 4 | Evaluation, Dashboard and Integration |

### Member 1 – Literature Review and RAG

- Retrieve scientific papers.
- Extract text from PDF documents.
- Split documents into chunks.
- Generate embeddings.
- Store and retrieve information using ChromaDB.

### Member 2 – AI Agents

- Integrate Google Gemini API.
- Develop literature review agents.
- Generate scientific hypotheses.
- Coordinate agents using LangGraph.

### Member 3 – Code Generation and Execution

- Generate Python experiment scripts.
- Validate generated Python code.
- Execute experiments inside Docker containers.
- Apply execution time and resource limits.
- Handle execution errors.
- Return experiment results to the evaluation module.

### Member 4 – Evaluation and Dashboard

- Evaluate experiment results.
- Perform statistical analysis.
- Generate visualizations.
- Develop the Streamlit dashboard.
- Integrate project modules.

## Requirements

- Python 3.11
- Visual Studio Code
- Git
- Docker Desktop
- Google Gemini API key (for AI-powered features)

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AutoSciAgent
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure environment variables

Copy `.env.example` to `.env`.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never upload `.env` to GitHub.

### 6. Install and start Docker Desktop

Install Docker Desktop and make sure it is running.

Verify the installation:

```bash
docker --version
docker run hello-world
```

## Open in VS Code

Open the project folder:

```bash
code .
```

1. Install the recommended VS Code extensions.
2. Select the Python interpreter from `.venv`.
3. Confirm that dependencies are installed.
4. Open the integrated terminal.
5. Build the sandbox Docker image.
6. Run the offline demo before using Gemini.

On Windows, the virtual environment interpreter is:

```text
.venv\Scripts\python.exe
```

## Try It

### Run the Member 3 offline demo

No Gemini API key is required:

```bash
python scripts/run_member3_demo.py --offline
```

### Run the Gemini-powered demo

```bash
python scripts/run_member3_demo.py --hypothesis "Drug A lowers blood pressure more than placebo."
```

### Build the Docker sandbox image

```bash
python scripts/build_sandbox_image.py
```

### Run sandbox security tests

```bash
python scripts/test_sandbox_security.py
```

### Run all tests

```bash
python -m pytest -v
```

### Start the Streamlit dashboard

```bash
python -m streamlit run autosci/dashboard/app.py
```

## VS Code Shortcuts

| Action | How to access |
|---|---|
| Run offline demo | F5 → Member 3 demo (offline) |
| Run Gemini demo | F5 → Member 3 demo (Gemini) |
| Build sandbox image | Terminal → Run Task |
| Run security probes | F5 → Sandbox security probes |
| Run tests | Testing sidebar or pytest launch configuration |
| Start dashboard | F5 → Streamlit dashboard |

## Security

Generated Python code must never be executed directly on the host machine.

The Docker sandbox should use appropriate security restrictions, including:

- Network access disabled.
- Non-root execution.
- CPU and memory limits.
- Execution timeouts.
- Restricted filesystem access.
- No privileged container mode.

Code validation alone does not guarantee that generated code is safe. Sandbox security tests should be performed before executing generated experiments.

## GitHub Workflow

The project uses GitHub for collaborative development.

Recommended branches:

- `main`
- `literature-module`
- `agent-module`
- `execution-module`
- `dashboard-module`

Each team member should work on their assigned branch, commit changes regularly, and submit a pull request for review before merging into `main`.

## Expected Outcome

The final system aims to provide an automated scientific discovery workflow that reduces manual research effort and helps researchers explore, test, and evaluate scientific hypotheses.

## Disclaimer

This project is intended for research and educational purposes. AI-generated hypotheses, code, and experimental results require independent validation by researchers.
