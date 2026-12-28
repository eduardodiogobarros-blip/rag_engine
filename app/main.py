import io
import os
import re
from typing import Dict, List
import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(
    title="Universal Code & Document RAG Engine",
    description="100% offline, code-aware FastAPI RAG service for multi-module Python codebases and technical documentation.",
    version="1.3.0",
)

VECTOR_STORE: List[Dict[str, str]] = []


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, str]]


UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Universal Code & Document RAG Engine</title>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: #0f172a; color: #e2e8f0; display: flex; height: 100vh; }
    .sidebar { width: 320px; background: #1e293b; padding: 20px; border-right: 1px solid #334155; display: flex; flex-direction: column; gap: 16px; }
    .main { flex: 1; display: flex; flex-direction: column; padding: 20px; gap: 16px; }
    h2 { margin: 0; font-size: 1.1rem; color: #f8fafc; }
    p.sub { margin: 4px 0 0; font-size: 0.82rem; color: #94a3b8; }
    .upload-box { border: 2px dashed #475569; border-radius: 8px; padding: 16px; text-align: center; background: #0f172a; }
    input[type="file"] { width: 100%; font-size: 0.82rem; color: #cbd5e1; margin-bottom: 10px; }
    button { background: #2563eb; color: white; border: none; padding: 10px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 0.85rem; }
    button:hover { background: #1d4ed8; }
    button.danger { background: #dc2626; width: 100%; }
    button.danger:hover { background: #b91c1c; }
    .file-list { flex: 1; overflow-y: auto; background: #0f172a; border-radius: 8px; padding: 12px; border: 1px solid #334155; font-size: 0.85rem; }
    .file-item { padding: 6px 8px; border-bottom: 1px solid #1e293b; color: #38bdf8; word-break: break-all; }
    .chat-box { flex: 1; overflow-y: auto; background: #1e293b; border-radius: 8px; padding: 20px; border: 1px solid #334155; display: flex; flex-direction: column; gap: 14px; }
    .msg { padding: 12px 16px; border-radius: 8px; max-width: 85%; line-height: 1.5; font-size: 0.92rem; white-space: pre-wrap; }
    .msg.user { background: #2563eb; align-self: flex-end; color: #fff; }
    .msg.bot { background: #0f172a; align-self: flex-start; border: 1px solid #334155; }
    details { margin-top: 10px; background: #1e293b; padding: 8px 12px; border-radius: 6px; font-size: 0.8rem; }
    summary { cursor: pointer; color: #38bdf8; font-weight: 600; }
    pre { overflow-x: auto; white-space: pre-wrap; color: #cbd5e1; margin: 8px 0 0; }
    .input-row { display: flex; gap: 10px; }
    textarea { flex: 1; background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 12px; font-size: 0.92rem; resize: none; height: 54px; }
    .status { font-size: 0.8rem; color: #4ade80; min-height: 18px; }
  </style>
</head>
<body>
  <div class="sidebar">
    <div>
      <h2>RAG Knowledge Base</h2>
      <p class="sub">Upload .py, .md, .pdf, .txt, or .yaml</p>
    </div>
    <div class="upload-box">
      <input type="file" id="fileInput" multiple accept=".py,.md,.pdf,.txt,.yml,.yaml,.json" />
      <button style="width:100%" onclick="uploadFiles()">Upload & Index Files</button>
    </div>
    <div class="status" id="statusText"></div>
    <div class="file-list" id="fileList">No files indexed yet.</div>
    <button class="danger" onclick="resetStore()">Clear Index</button>
  </div>

  <div class="main">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <div>
        <h2>Code & Document RAG Assistant</h2>
        <p class="sub">100% Offline Local LLM Inference &bull; Cross-Module Q&amp;A</p>
      </div>
      <a href="/docs" style="color:#38bdf8; font-size:0.85rem; text-decoration:none;">API Docs (/docs) &rarr;</a>
    </div>
    <div class="chat-box" id="chatBox">
      <div class="msg bot">Upload your codebase modules or technical PDFs on the left, then ask a question below.</div>
    </div>
    <div class="input-row">
      <textarea id="questionInput" placeholder="Ask about your uploaded code or documents... (Enter to send)" onkeydown="if(event.key==='Enter' && !event.shiftKey){event.preventDefault(); askQuestion();}"></textarea>
      <button onclick="askQuestion()">Send</button>
    </div>
  </div>

  <script>
    async function refreshFiles() {
      const res = await fetch('/health');
      const data = await res.json();
      const list = document.getElementById('fileList');
      if (!data.indexed_files || data.indexed_files.length === 0) {
        list.innerHTML = 'No files indexed yet.';
      } else {
        list.innerHTML = data.indexed_files.map(f => `<div class="file-item">${f}</div>`).join('');
      }
    }

    async function uploadFiles() {
      const input = document.getElementById('fileInput');
      const status = document.getElementById('statusText');
      if (!input.files.length) { status.textContent = 'Select at least one file.'; return; }
      const formData = new FormData();
      for (const f of input.files) formData.append('files', f);
      status.textContent = 'Indexing...';
      const res = await fetch('/upload', { method: 'POST', body: formData });
      const data = await res.json();
      if (res.ok) {
        status.textContent = `Indexed ${data.total_indexed_chunks} total blocks.`;
        input.value = '';
        refreshFiles();
      } else {
        status.textContent = data.detail || 'Upload failed.';
      }
    }

    async function resetStore() {
      await fetch('/reset', { method: 'DELETE' });
      document.getElementById('statusText').textContent = 'Index cleared.';
      refreshFiles();
    }

    async function askQuestion() {
      const input = document.getElementById('questionInput');
      const chat = document.getElementById('chatBox');
      const q = input.value.trim();
      if (!q) return;

      chat.innerHTML += `<div class="msg user">${q.replace(/</g, '&lt;')}</div>`;
      input.value = '';
      const loadingId = 'msg-' + Date.now();
      chat.innerHTML += `<div class="msg bot" id="${loadingId}"><em>Thinking with local LLM...</em></div>`;
      chat.scrollTop = chat.scrollHeight;

      const res = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, top_k: 4 })
      });
      const data = await res.json();
      document.getElementById(loadingId)?.remove();
      if (!res.ok) {
        chat.innerHTML += `<div class="msg bot">Error: ${data.detail}</div>`;
      } else {
        const sourcesHtml = (data.sources || []).map(s =>
          `<details><summary>Source: ${s.source}</summary><pre>${s.text.replace(/</g, '&lt;')}</pre></details>`
        ).join('');
        chat.innerHTML += `<div class="msg bot">${data.answer.replace(/</g, '&lt;')}${sourcesHtml}</div>`;
      }
      chat.scrollTop = chat.scrollHeight;
    }

    refreshFiles();
  </script>
</body>
</html>
"""


def chunk_python_code(text: str, source: str, max_chunk_size: int = 1400) -> List[Dict[str, str]]:
    """Split Python modules along top-level class/def boundaries to preserve complete control functions."""
    blocks = re.split(r"(?=\n(?:def |class |async def ))", text.strip())
    chunks: List[Dict[str, str]] = []
    current_block = ""

    for block in blocks:
        if len(current_block) + len(block) <= max_chunk_size:
            current_block += block
        else:
            if current_block.strip():
                chunks.append({"source": source, "text": current_block.strip()})
            current_block = block

    if current_block.strip():
        chunks.append({"source": source, "text": current_block.strip()})
    return chunks


def chunk_text(text: str, source: str, chunk_size: int = 1200, overlap: int = 200) -> List[Dict[str, str]]:
    if source.lower().endswith(".py"):
        return chunk_python_code(text, source, max_chunk_size=chunk_size)

    chunks: List[Dict[str, str]] = []
    start = 0
    clean_text = text.strip()
    while start < len(clean_text):
        end = start + chunk_size
        chunks.append({"source": source, "text": clean_text[start:end]})
        start += chunk_size - overlap
    return chunks


def extract_text(filename: str, content: bytes) -> str:
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if lower_name.endswith((".md", ".py", ".txt", ".yml", ".yaml", ".json")):
        return content.decode("utf-8", errors="ignore")
    raise HTTPException(status_code=400, detail=f"Unsupported file type: {filename}")


def retrieve_chunks(question: str, top_k: int = 4) -> List[Dict[str, str]]:
    if not VECTOR_STORE:
        return []
    corpus = [f"{item['source']}\n{item['text']}" for item in VECTOR_STORE]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus + [question])
        similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
        ranked_indices = similarities.argsort()[::-1][:top_k]
        matches = [VECTOR_STORE[i] for i in ranked_indices if similarities[i] > 0]
        return matches if matches else VECTOR_STORE[:top_k]
    except ValueError:
        return VECTOR_STORE[:top_k]


def generate_answer(question: str, context_chunks: List[Dict[str, str]]) -> str:
    if not context_chunks:
        return "No relevant context found in uploaded files. Please upload documents or code modules first."

    indexed_files = sorted({item["source"] for item in VECTOR_STORE})
    formatted_context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text'][:1200]}" for c in context_chunks
    )

    system_prompt = (
        "You are a concise engineering AI assistant. Indexed files: "
        + ", ".join(indexed_files)
        + ". Answer using ONLY exact formulas, parameters, and logic found in the code below. "
        "Do NOT guess or repeat the user question. Cite [Source: filename]."
    )

    ollama_url = "http://" + "127.0.0.1:11434/api/chat"
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:1.5b")
    try:
        res = httpx.post(
            ollama_url,
            json={
                "model": ollama_model,
                "stream": False,
                "options": {"num_predict": 200, "num_ctx": 3072, "temperature": 0.1},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Context:\n{formatted_context}\n\nQuestion: {question}"},
                ],
            },
            timeout=180.0,
        )
        if res.status_code == 200:
            return res.json()["message"]["content"]
    except Exception as exc:
        return (
            f"Local Ollama service unavailable ({type(exc).__name__}). "
            f"Retrieved {len(context_chunks)} blocks across: {', '.join(sorted({c['source'] for c in context_chunks}))}."
        )

    return "Local Ollama returned an unexpected status."


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return UI_HTML


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "indexed_chunks": len(VECTOR_STORE),
        "indexed_files": sorted({item["source"] for item in VECTOR_STORE}),
    }


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    uploaded_summary = []
    for file in files:
        if not file.filename:
            continue
        content = await file.read()
        text = extract_text(file.filename, content)
        new_chunks = chunk_text(text, source=file.filename)
        VECTOR_STORE.extend(new_chunks)
        uploaded_summary.append({"filename": file.filename, "chunks_added": len(new_chunks)})

    if not uploaded_summary:
        raise HTTPException(status_code=400, detail="No valid files uploaded.")

    return {
        "uploaded": uploaded_summary,
        "total_indexed_chunks": len(VECTOR_STORE),
    }


@app.delete("/reset")
def reset_store():
    VECTOR_STORE.clear()
    return {"status": "cleared", "indexed_chunks": 0}


@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    if not VECTOR_STORE:
        raise HTTPException(status_code=400, detail="Knowledge base is empty. Upload files first.")
    matches = retrieve_chunks(payload.question, top_k=payload.top_k)
    answer = generate_answer(payload.question, matches)
    return QueryResponse(answer=answer, sources=matches)
