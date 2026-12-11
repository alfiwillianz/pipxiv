"""PDF-backed small RAG pipeline and structured TLDR generation."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from urllib.request import Request, urlopen

from pypdf import PdfReader


LOGGER = logging.getLogger(__name__)

DEFAULT_TLDR_LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_TLDR_LLM_MODEL = "lfm3-1.7b"
LLM_TIMEOUT = float(os.environ.get("TLDR_LLM_TIMEOUT", os.environ.get("LLM_TIMEOUT", "120")))
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 240
LLM_USER_AGENT = os.environ.get(
    "LLM_USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
)

# Keep RAG context compact so LFM3-1.7B prefill stays fast (~5-8s on Vulkan).
MAX_PDF_PAGES = 25
CHUNK_WORDS = 180
CHUNK_OVERLAP_WORDS = 35
MIN_CHUNK_WORDS = 20
RAG_TOP_K = 5
RAG_MAX_CONTEXT_CHARS = 5500

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "for",
    "from", "has", "have", "in", "into", "is", "it", "its", "may", "of", "on",
    "or", "our", "such", "that", "the", "their", "these", "this", "to", "use",
    "used", "using", "was", "we", "were", "which", "with",
})

TOKEN_RE = re.compile(r"[a-z0-9]+")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
REFERENCES_HEADING_RE = re.compile(
    r"(?im)^(?:\s*(?:\d+\.?|[IVX]+\.?)\s+)?(references|bibliography|acknowledg(?:e)?ments?)\s*$"
)
SECTION_HEADING_RE = re.compile(
    r"(?im)^(?:\s*(?:\d+(?:\.\d+)?\.?|[IVX]+\.?)\s+)?"
    r"(abstract|introduction|background|related work|problem(?:\s+statement|\s+formulation)?|"
    r"method(?:ology|s)?|approach|architecture|framework|model|algorithm|design|"
    r"experiments?|experimental(?:\s+setup|\s+results?)?|evaluation|results?(?:\s+and\s+discussion)?|"
    r"discussion|ablation(?:\s+study)?|conclusion(?:s)?|limitations?)\b[^\n]{0,60}$"
)
STRUCTURED_LABEL_RE = re.compile(
    r"(?im)^\s*(?:(?:line\s*\d+\s*:\s*|\d+[.)]\s*|[-*•]\s*))?"
    r"(?:\*\*)?(problem|method|key\s+result)(?:\*\*)?\s*:\s*(.+?)\s*$"
)

FACET_QUERIES: tuple[tuple[str, str, dict[str, float]], ...] = (
    (
        "problem",
        "problem motivation challenge limitation bottleneck gap existing prior work issue",
        {"introduction": 1.3, "problem": 1.35, "abstract": 1.2, "background": 1.15},
    ),
    (
        "method",
        "propose introduce method approach architecture algorithm framework model design mechanism",
        {"method": 1.35, "approach": 1.35, "architecture": 1.3, "framework": 1.3, "model": 1.25},
    ),
    (
        "results",
        "experiment evaluation benchmark result accuracy outperforms speedup latency improvement reduction ablation conclusion finding",
        {"results": 1.4, "experiments": 1.3, "evaluation": 1.3, "conclusion": 1.3, "discussion": 1.2},
    ),
)

SYSTEM_PROMPT = (
    "You summarize scientific papers using ONLY the provided title, abstract, and PDF excerpts. "
    "Output exactly 3 plain-text lines, one concise sentence per line, using these exact prefixes:\n"
    "Line 1 must start with 'Problem: ' and state the specific problem or limitation the paper addresses.\n"
    "Line 2 must start with 'Method: ' and state the specific method, model, or approach proposed.\n"
    "Line 3 must start with 'Key Result: ' and state the main empirical finding with concrete numbers if stated.\n"
    "Use only facts explicitly stated in the provided text. "
    "Do not output headings, bullet points, markdown, preamble, or follow-up commentary."
)


@dataclass(frozen=True)
class Chunk:
    index: int
    section: str
    text: str


def _canonical_section(heading: str) -> str:
    lowered = heading.lower()
    if "abstract" in lowered:
        return "abstract"
    if "intro" in lowered:
        return "introduction"
    if "problem" in lowered:
        return "problem"
    if "background" in lowered or "related" in lowered:
        return "background"
    if any(k in lowered for k in ("method", "approach", "architecture", "framework", "model", "algorithm", "design")):
        return "method"
    if any(k in lowered for k in ("result", "experiment", "evaluation", "ablation")):
        return "results"
    if any(k in lowered for k in ("conclusion", "discussion", "limitation")):
        return "conclusion"
    return "body"


def _tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if len(tok) > 1 and tok not in STOPWORDS]


def extract_pdf_text(pdf_bytes: bytes, *, max_pages: int = MAX_PDF_PAGES) -> str:
    """Extract and clean text from PDF bytes, trimming trailing references."""
    if not pdf_bytes:
        return ""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages: list[str] = []
    for page in reader.pages[:max_pages]:
        raw = page.extract_text() or ""
        if raw.strip():
            pages.append(raw)
    if not pages:
        return ""

    text = "\n\n".join(pages)
    # Rejoin hyphenated line breaks common in two-column papers.
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)
    # Normalize spaces on each line while keeping paragraph breaks for heading detection.
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # Drop References / Bibliography section if it starts in the latter half of the text.
    cutoff_min = len(text) // 2
    for match in REFERENCES_HEADING_RE.finditer(text):
        if match.start() >= cutoff_min:
            text = text[: match.start()].rstrip()
            break
    return text


def chunk_document(
    text: str,
    *,
    chunk_words: int = CHUNK_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split extracted paper text into overlapping, section-tagged chunks."""
    if not text or not text.strip():
        return []

    sections: list[tuple[str, str]] = []
    current_section = "body"
    buffer: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = SECTION_HEADING_RE.match(stripped)
        if match and len(stripped.split()) <= 10:
            if buffer:
                sections.append((current_section, " ".join(buffer)))
                buffer = []
            current_section = _canonical_section(match.group(1))
        else:
            buffer.append(stripped)
    if buffer:
        sections.append((current_section, " ".join(buffer)))

    chunks: list[Chunk] = []
    step = max(1, chunk_words - overlap_words)
    for section_name, section_text in sections:
        words = section_text.split()
        if len(words) < MIN_CHUNK_WORDS:
            continue
        if len(words) <= chunk_words:
            chunks.append(Chunk(index=len(chunks), section=section_name, text=" ".join(words)))
            continue
        for start in range(0, len(words), step):
            piece = words[start : start + chunk_words]
            if len(piece) < MIN_CHUNK_WORDS and chunks:
                break
            chunks.append(Chunk(index=len(chunks), section=section_name, text=" ".join(piece)))
            if start + chunk_words >= len(words):
                break
    return chunks


def _bm25_scores(
    tokenized_docs: list[list[str]],
    query_tokens: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n_docs = len(tokenized_docs)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    doc_lens = [len(doc) for doc in tokenized_docs]
    avgdl = sum(doc_lens) / n_docs or 1.0
    doc_freqs: Counter[str] = Counter()
    term_counts = [Counter(doc) for doc in tokenized_docs]
    for counts in term_counts:
        for term in counts:
            doc_freqs[term] += 1

    scores = [0.0] * n_docs
    for q in set(query_tokens):
        df = doc_freqs.get(q, 0)
        if df == 0:
            continue
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        for i, counts in enumerate(term_counts):
            tf = counts.get(q, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
            scores[i] += idf * (tf * (k1 + 1.0)) / denom
    return scores


def retrieve_rag_chunks(
    chunks: list[Chunk],
    *,
    top_k: int = RAG_TOP_K,
    max_chars: int = RAG_MAX_CONTEXT_CHARS,
) -> list[Chunk]:
    """Select the top-K most informative chunks across Problem/Method/Results facets."""
    if not chunks:
        return []
    if len(chunks) <= top_k:
        selected = list(chunks)
    else:
        tokenized = [_tokenize(chunk.text) for chunk in chunks]
        ranked_per_facet: list[list[tuple[float, int]]] = []
        combined_scores = [0.0] * len(chunks)

        for _facet_name, query, section_boosts in FACET_QUERIES:
            raw_scores = _bm25_scores(tokenized, _tokenize(query))
            boosted = [
                (score * section_boosts.get(chunks[i].section, 1.0), i)
                for i, score in enumerate(raw_scores)
            ]
            boosted.sort(key=lambda item: item[0], reverse=True)
            ranked_per_facet.append(boosted)
            for score, idx in boosted:
                combined_scores[idx] += score

        chosen_indices: list[int] = []
        # Guarantee coverage across Problem, Method, and Results facets first.
        for ranked in ranked_per_facet:
            for score, idx in ranked:
                if idx not in chosen_indices and score > 0:
                    chosen_indices.append(idx)
                    break

        # Fill remaining slots by overall relevance.
        overall = sorted(range(len(chunks)), key=lambda i: combined_scores[i], reverse=True)
        for idx in overall:
            if len(chosen_indices) >= top_k:
                break
            if idx not in chosen_indices:
                chosen_indices.append(idx)

        chosen_indices.sort()
        selected = [chunks[i] for i in chosen_indices]

    # Enforce character budget while preserving document order.
    budgeted: list[Chunk] = []
    used = 0
    for chunk in selected:
        if budgeted and used + len(chunk.text) > max_chars:
            continue
        budgeted.append(chunk)
        used += len(chunk.text)
    return budgeted


def build_rag_context(
    abstract: str = "",
    *,
    pdf: bytes | None = None,
    title: str = "",
) -> str:
    """Build compact prompt context from retrieved PDF chunks and/or abstract."""
    parts: list[str] = []
    if title:
        parts.append(f"[Title]\n{title.strip()}")
    if abstract and abstract.strip():
        parts.append(f"[Abstract]\n{abstract.strip()}")

    if pdf:
        try:
            pdf_text = extract_pdf_text(pdf)
            chunks = chunk_document(pdf_text)
            retrieved = retrieve_rag_chunks(chunks)
            if retrieved:
                excerpts = [
                    f"[Excerpt {i} — {chunk.section.title()}]\n{chunk.text}"
                    for i, chunk in enumerate(retrieved, start=1)
                ]
                parts.append("\n\n".join(excerpts))
        except Exception:
            LOGGER.warning("PDF text extraction failed; falling back to abstract for TLDR", exc_info=True)

    return "\n\n".join(parts).strip()


def _looks_like_meta_commentary(text: str) -> bool:
    """True when the model critiqued the input instead of summarizing it."""
    lowered = text.lower()
    markers = (
        "this reads like", "this looks like", "this is a strong", "this is a solid",
        "a few observations", "what works well", "here are some", "i can help",
        "if you're writing", "if you are writing", "if you'd like", "would you like",
        "let me know", "in case you're", "when writing", "a couple of", "some suggestions",
        "consider ", "reviewer or reader", "the abstract is",
    )
    if any(marker in lowered for marker in markers):
        return True
    # Allow bold labels in our structured 3-line output, but reject markdown essays.
    without_labels = re.sub(r"(?i)\*\*(problem|method|key result):\*\*", "", lowered)
    return without_labels.count("**") >= 2


def _extractive_tldr(abstract: str, max_words: int = 35) -> str:
    """Deterministic fallback: the abstract's first sentence, trimmed."""
    first_sentence = re.split(r"(?<=[.!?])\s+", " ".join(abstract.split()), maxsplit=1)[0]
    words = first_sentence.split()
    if len(words) > max_words:
        first_sentence = " ".join(words[:max_words]).rstrip(",;:") + "..."
    return first_sentence[:1024]


def _trim_trailing_commentary(text: str) -> str:
    for marker in (
        " If you'd like",
        " If you are writing",
        " If you're writing",
        " Let me know",
        " Would you like",
        " I can help",
    ):
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx].rstrip()
    return text


def _normalize_tldr(text: str, abstract: str = "") -> str | None:
    """Normalize model output into either the 3-line structured summary or a clean paragraph."""
    if not text:
        return _extractive_tldr(abstract) if abstract else None

    cleaned = THINK_BLOCK_RE.sub("", text)
    cleaned = re.sub(r"`+", "", cleaned).strip()
    if not cleaned:
        return _extractive_tldr(abstract) if abstract else None

    # Check for our structured 3-line format (Problem / Method / Key Result).
    labeled: dict[str, str] = {}
    for match in STRUCTURED_LABEL_RE.finditer(cleaned):
        key = " ".join(match.group(1).lower().split())
        value = " ".join(match.group(2).replace("**", "").split())
        value = _trim_trailing_commentary(value)
        if value and key not in labeled:
            labeled[key] = value

    if len(labeled) >= 2:
        ordered_labels = (
            ("problem", "Problem"),
            ("method", "Method"),
            ("key result", "Key Result"),
        )
        lines = [
            f"**{display}:** {labeled[key]}"
            for key, display in ordered_labels
            if key in labeled
        ]
        result = "\n".join(lines)
        if _looks_like_meta_commentary(result):
            return _extractive_tldr(abstract) if abstract else None
        return result[:1024] or None

    # Fallback: single clean plain-text paragraph (for abstract-only / legacy responses).
    cleaned = re.sub(r"(?i)^\s*(tl;?dr|summary|abstract)\b\s*[:\-–]?\s*", "", cleaned, count=1)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", " ", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*•]\s+", " ", cleaned)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", cleaned)
    cleaned = cleaned.replace("**", "")
    cleaned = _trim_trailing_commentary(" ".join(cleaned.split()))
    if not cleaned or _looks_like_meta_commentary(cleaned):
        return _extractive_tldr(abstract) if abstract else None
    return cleaned[:1024] or None


def _llm_config() -> tuple[str, str, str, float]:
    url = os.environ.get("TLDR_LLM_BASE_URL") or os.environ.get("LLM_BASE_URL") or DEFAULT_TLDR_LLM_URL
    model = os.environ.get("TLDR_LLM_MODEL") or os.environ.get("LLM_MODEL") or DEFAULT_TLDR_LLM_MODEL
    api_key = os.environ.get("TLDR_LLM_API_KEY", "")
    if not api_key and not os.environ.get("TLDR_LLM_BASE_URL"):
        api_key = os.environ.get("LLM_API_KEY", "")
    timeout = float(os.environ.get("TLDR_LLM_TIMEOUT", os.environ.get("LLM_TIMEOUT", str(LLM_TIMEOUT))))
    return url, model, api_key, timeout


def generate_tldr(
    abstract: str = "",
    *,
    pdf: bytes | None = None,
    title: str = "",
) -> str | None:
    """Generate a structured 3-line TLDR using PDF RAG when available, else the abstract."""
    context = build_rag_context(abstract, pdf=pdf, title=title)
    if not context:
        return None

    url, model, api_key, timeout = _llm_config()
    payload = {
        "model": model,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ],
    }
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": LLM_USER_AGENT,
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read())
    content = result["choices"][0]["message"].get("content") or ""
    return _normalize_tldr(content, abstract)
