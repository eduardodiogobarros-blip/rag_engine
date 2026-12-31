import ast
import re
from typing import Dict, List, Tuple
from urllib.parse import urlparse

CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n(.*?)```", re.DOTALL)
URL_RE = re.compile(r"https?://[^\s\"'<>`)\]]+")

PLACEHOLDER_DOMAINS = {"example.com", "example.org", "your-domain.com", "yourdomain.com", "placeholder.com"}


def extract_code_blocks(text: str) -> List[Tuple[str, str]]:
    blocks = CODE_BLOCK_RE.findall(text)
    if blocks:
        return [(lang.lower().strip(), code) for lang, code in blocks]
    # Fallback if raw HTML was returned without markdown fences
    if "<!doctype html" in text.lower() or "<html" in text.lower():
        return [("html", text)]
    return []


def audit_urls(text: str) -> List[str]:
    issues: List[str] = []
    urls = set(URL_RE.findall(text))
    for raw_url in urls:
        clean_url = raw_url.rstrip(".,;:")
        parsed = urlparse(clean_url)
        if not parsed.scheme or not parsed.netloc:
            issues.append(f"Malformed URL: {clean_url}")
            continue
        host = parsed.netloc.split(":")[0].lower()
        if host in PLACEHOLDER_DOMAINS:
            issues.append(f"Placeholder URL detected ({clean_url}) — replace with real endpoint or relative path.")
        if "${" in clean_url or "{{" in clean_url:
            continue
        if "." not in host and host != "localhost" and not host.replace(".", "").isdigit():
            issues.append(f"Invalid hostname in URL: {clean_url}")
    return issues


def audit_code_blocks(blocks: List[Tuple[str, str]]) -> List[str]:
    issues: List[str] = []
    if not blocks:
        issues.append("No fenced code block or complete HTML document found in builder output.")
        return issues

    for idx, (lang, code) in enumerate(blocks, start=1):
        stripped = code.strip()
        if not stripped:
            issues.append(f"Block #{idx} ({lang or 'text'}) is empty.")
            continue

        if lang in ("py", "python"):
            try:
                ast.parse(stripped)
            except SyntaxError as exc:
                issues.append(f"Python syntax error in block #{idx} at line {exc.lineno}: {exc.msg}")
            if "except:" in stripped:
                issues.append(f"Block #{idx} uses bare 'except:' — specify explicit Exception types.")

        elif lang in ("html", "htm") or "<html" in stripped.lower():
            low = stripped.lower()
            if "<script" in low and "</script>" not in low:
                issues.append(f"HTML block #{idx} has an unclosed <script> tag.")
            if "<style" in low and "</style>" not in low:
                issues.append(f"HTML block #{idx} has an unclosed <style> tag.")
            if "<html" in low and "</html>" not in low:
                issues.append(f"HTML block #{idx} is truncated (missing </html>).")

        if "TODO" in stripped or "FIXME" in stripped or "pass  #" in stripped:
            issues.append(f"Block #{idx} contains unfinished placeholder comments (TODO/FIXME).")

    return issues


def run_static_audit(draft: str) -> Dict[str, object]:
    blocks = extract_code_blocks(draft)
    issues = audit_code_blocks(blocks) + audit_urls(draft)
    urls_found = len(set(URL_RE.findall(draft)))
    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "blocks_checked": len(blocks),
        "urls_checked": urls_found,
    }
