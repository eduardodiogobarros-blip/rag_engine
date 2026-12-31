import os
from typing import List, Tuple

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
REASONING_KEYWORDS = (
    "prove", "derive", "architecture", "optimize", "security audit",
    "trade-off", "tradeoff", "analyze", "mathematical", "formulation", "compare"
)
CODING_KEYWORDS = (
    "write", "implement", "refactor", "function", "class", "html",
    "css", "javascript", "python", "script", "bug", "fix", "debug", "code"
)

def select_best_model(
    question: str,
    mode: str,
    indexed_files: List[str],
    has_nvidia_key: bool,
) -> Tuple[str, str, str]:
    """Return (provider, model_id, reason) tailored to the requested task."""
    q_lower = question.lower().strip()
    default_ollama = os.getenv("OLLAMA_MODEL", "huihui_ai/qwen3-abliterated:14b").strip()

    # 1. Offline / Local-only fallback when no NVIDIA API key is configured
    if not has_nvidia_key:
        if mode == "builder" or any(k in q_lower for k in CODING_KEYWORDS):
            return ("ollama", default_ollama, "Local GPU coding/builder task")
        return ("ollama", default_ollama, "Local GPU offline inference")

    # 2. Vision / Image files indexed -> Nemotron Super VL 120B
    if any(f.lower().endswith(IMAGE_EXTS) for f in indexed_files):
        return ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b", "Image/Vision context detected")

    # 3. Heavy Reasoning / Architecture / Long complex prompts -> Nemotron Ultra 550B
    if len(question) > 550 or any(k in q_lower for k in REASONING_KEYWORDS):
        return ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b", "Deep reasoning & architecture task")

    # 4. Code Generation / Web Builder -> Qwen 4 35B-A3B
    if mode == "builder" or any(k in q_lower for k in CODING_KEYWORDS):
        return ("nvidia", "qwen/qwen4-35b-a3b", "Code & web generation task")

    # 5. Fast General RAG Q&A -> Nemotron 3.5 Lightning 30B
    return ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b", "Fast RAG retrieval & synthesis")
