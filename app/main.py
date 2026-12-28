import io
import os
import re
from typing import Dict, List
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(
    title="Universal Code & Document RAG Engine",
    description="Code-aware FastAPI RAG service for multi-module Python codebases and technical documentation.",
    version="1.1.0",
)

VECTOR_STORE: List[Dict[str, str]] = []


class QueryRequest(BaseModel):
    question: str
    top_k: int = 6


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, str]]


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


def retrieve_chunks(question: str, top_k: int = 6) -> List[Dict[str, str]]:
    if not VECTOR_STORE:
        return []
    corpus = [f"{item['source']}\n{item['text']}" for item in VECTOR_STORE]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus + [question])
    except ValueError:
        return VECTOR_STORE[:top_k]

    similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    ranked_indices = similarities.argsort()[::-1][:top_k]
    return [VECTOR_STORE[i] for i in ranked_indices if similarities[i] > 0]


def generate_answer(question: str, context_chunks: List[Dict[str, str]]) -> str:
    if not context_chunks:
        return "No relevant context found in uploaded files. Please upload documents or code modules first."

    indexed_files = sorted({item["source"] for item in VECTOR_STORE})
    formatted_context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    )

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        return (
            "MISTRAL_API_KEY not configured (running in retrieval-only mode). "
            f"Retrieved {len(context_chunks)} relevant code/doc blocks across: {', '.join({c['source'] for c in context_chunks})}."
        )

    from mistralai import Mistral

    client = Mistral(api_key=api_key)
    system_prompt = (
        "You are a senior systems and AI engineering assistant. You are analyzing a multi-module codebase "
        f"containing these indexed files: {', '.join(indexed_files)}. "
        "Synthesize how functions and modules interact across files using ONLY the provided context excerpts. "
        "Cite the exact [Source: filename] for every technical claim. If information is missing, state it clearly."
    )
    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{formatted_context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "indexed_chunks": len(VECTOR_STORE),
        "indexed_files": sorted({item["source"] for item in VECTOR_STORE}),
    }


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload one or multiple codebase/documentation files in a single request."""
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
        raise HTTPException(status_code=400, detail="Knowledge base is empty. Upload files via POST /upload first.")
    matches = retrieve_chunks(payload.question, top_k=payload.top_k)
    answer = generate_answer(payload.question, matches)
    return QueryResponse(answer=answer, sources=matches)
