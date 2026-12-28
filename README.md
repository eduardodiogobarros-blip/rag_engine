# Universal Code & Document RAG Engine

A code-aware **FastAPI Retrieval-Augmented Generation (RAG)** service engineered for rapid prototyping over multi-module Python codebases (such as `motosim_bench`) and technical PDFs.

## Key Capabilities
- **Code-Aware Chunking:** Splits `.py` modules along function (`def`) and class (`class`) boundaries to preserve complete control logic and mathematical formulations.
- **Multi-File Batch Ingestion (`POST /upload`):** Upload multiple `.py`, `.md`, `.pdf`, `.txt`, or `.yaml` files simultaneously.
- **Cross-Module Retrieval & Grounded Synthesis (`POST /ask`):** Retrieves the top `k=6` blocks across files, injects an indexed file manifest into the system prompt, and generates source-cited answers via Mistral (`mistral-small-latest`).
- **Automated DevSecOps Gate:** Validated on every push with GitHub Actions (`Pytest` cross-module tests, `Ruff`, and `Bandit` SAST security scanning).

## Quickstart (Ubuntu / Linux)

### 1. System Prerequisites (First-Time Setup)
Ensure Python virtual environment support and Git are installed:
```bash
sudo apt update && sudo apt install -y python3-pip python3-venv git
```

### 2. Clone Repository & Activate Virtual Environment
```bash
git clone https://github.com/eduardodiogobarros-blip/rag_engine
cd rag_engine
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies & Launch API
```bash
pip install -r requirements.txt
export MISTRAL_API_KEY="your_api_key_here" # Optional: runs in retrieval-only mode if omitted
uvicorn app.main:app --reload
```
Open `http://127.0.0` in your browser to upload multiple `.py` files and query your codebase interactively.
