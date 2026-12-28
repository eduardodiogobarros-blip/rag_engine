# Universal Code & Document RAG Engine


A code-aware **FastAPI Retrieval-Augmented Generation (RAG)** service engineered for rapid prototyping over multi-module Python codebases (such as `motosim_bench`) and technical PDFs — built for **100% offline, local-only execution** using open-source LLMs via **Ollama**.


![RAG Engine Demo](demo.gif)

> **Performance Note:** Response generation speed depends on your local hardware (CPU vs. GPU) and chosen Ollama model size. On CPU-only laptops, local inference may take 15–60 seconds per query (the demo GIF above trims the processing wait time).

## Key Capabilities
- **100% Offline & Local-Only:** Once dependencies and local model weights are downloaded, the entire stack (FastAPI web UI, PDF/code parsing, TF-IDF retrieval, and Ollama LLM inference) runs locally on `127.0.0.1` with zero external API calls, cloud dependencies, or internet access required.
- **Code-Aware Chunking:** Splits `.py` modules along function (`def`) and class (`class`) boundaries to preserve complete control logic and mathematical formulations.
- **Multi-File Batch Ingestion (`POST /upload`):** Upload multiple `.py`, `.md`, `.pdf`, `.txt`, or `.yaml` files simultaneously via the built-in dark-mode web UI (`/`) or REST API (`/docs`).
- **Local Open-Source LLM & Grounded Synthesis (`POST /ask`):** Retrieves the top `k=4` relevant code/document blocks and generates source-cited engineering answers locally using Ollama (`qwen2.5-coder:1.5b` by default, configurable via `OLLAMA_MODEL`).
- **Automated DevSecOps Gate:** Validated on every commit via GitHub Actions (`Pytest` cross-module tests, `Ruff`, and `Bandit` SAST security scanning).

## How Offline Mode Works
After initial setup, no data ever leaves your computer:
1. **Self-Contained Frontend (`/`):** All HTML, CSS, and JavaScript are served directly from FastAPI (`127.0.0.1:8000`) without external CDNs.
2. **In-Memory Local Indexing:** Document extraction (`pypdf`) and cosine-similarity search (`scikit-learn`) run entirely in local RAM.
3. **Local Model Inference (`127.0.0.1:11434`):** Queries are processed locally by Ollama using on-disk model weights (`qwen2.5-coder`), keeping sensitive source code and documents completely private.

## Quickstart (Ubuntu / Linux)

### 1. System Prerequisites & Local LLM (Ollama)
```bash
sudo apt update && sudo apt install -y curl git python3-pip python3-venv
URL="https://ollama.com""/install.sh" && curl -fsSL "\$URL" | sh
sudo systemctl enable --now ollama
ollama pull qwen2.5-coder:1.5b
```

### 2. Clone Repository & Launch Application
```bash
git clone https://github.com
cd rag_engine
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0` for interactive Swagger API docs) to upload files and query your codebase completely offline.

### Optional: Using a Larger Local Model
To use a larger model such as `qwen2.5-coder:3b` or `qwen2.5-coder:7b`:
```bash
ollama pull qwen2.5-coder:3b
export OLLAMA_MODEL="qwen2.5-coder:3b"
uvicorn app.main:app --reload
```
