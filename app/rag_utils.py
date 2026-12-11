import io
import json
import math
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "their", "they", "this", "to", "was", "were",
    "will", "with", "you", "your", "i", "we", "our", "can", "also",
}

DEPARTMENT_KEYWORDS: dict[str, dict[str, int]] = {
    "AI & Data Science": {
        "ai": 3, "machine": 2, "learning": 2, "ml": 3, "deep": 2,
        "nlp": 3, "llm": 3, "rag": 3, "langchain": 3, "pytorch": 3,
        "tensorflow": 3, "pandas": 2, "numpy": 2, "scikit": 3,
        "data": 2, "analytics": 2, "statistics": 2, "model": 2,
        "neural": 3, "embeddings": 3, "vector": 2, "powerbi": 2,
        "tableau": 2, "etl": 2, "spark": 2,
    },
    "Engineering": {
        "python": 2, "java": 2, "javascript": 2, "typescript": 2,
        "react": 3, "node": 2, "fastapi": 3, "django": 3, "flask": 3,
        "spring": 3, "backend": 3, "frontend": 3, "fullstack": 3,
        "api": 2, "rest": 2, "graphql": 2, "sql": 2, "postgres": 2,
        "mongodb": 2, "sqlite": 2, "software": 2, "developer": 2,
        "engineer": 2, "microservices": 3, "git": 1, "html": 1, "css": 1,
    },
    "DevOps & Cloud": {
        "aws": 3, "azure": 3, "gcp": 3, "docker": 3, "kubernetes": 3,
        "k8s": 3, "terraform": 3, "ansible": 3, "ci/cd": 3, "cicd": 3,
        "jenkins": 2, "github": 1, "linux": 2, "devops": 3, "cloud": 2,
        "prometheus": 3, "grafana": 3, "nginx": 2, "deployment": 2,
    },
    "QA & Testing": {
        "qa": 3, "testing": 3, "selenium": 3, "playwright": 3,
        "cypress": 3, "pytest": 3, "junit": 3, "automation": 2,
        "quality": 2, "bug": 2, "regression": 3, "postman": 2,
        "appium": 3, "test": 2,
    },
    "UI/UX Design": {
        "figma": 3, "ui": 3, "ux": 3, "wireframe": 3, "prototype": 3,
        "design": 2, "adobe": 2, "sketch": 3, "usability": 3,
        "user": 1, "typography": 2,
    },
    "Product Management": {
        "product": 3, "roadmap": 3, "stakeholder": 2, "agile": 2,
        "scrum": 2, "jira": 2, "backlog": 3, "kpi": 2, "okr": 2,
        "requirements": 2, "strategy": 2, "manager": 2,
    },
    "HR & People Operations": {
        "hr": 3, "recruitment": 3, "hiring": 3, "talent": 3,
        "onboarding": 3, "payroll": 2, "employee": 2, "relations": 2,
        "training": 2, "human": 2, "resources": 2, "interviewing": 2,
    },
    "Finance & Accounting": {
        "finance": 3, "accounting": 3, "audit": 3, "tax": 3,
        "bookkeeping": 3, "budget": 2, "gst": 3, "tally": 3,
        "balance": 2, "invoice": 2, "ledger": 3, "chartered": 3,
    },
    "Sales & Marketing": {
        "sales": 3, "marketing": 3, "seo": 3, "sem": 3, "crm": 3,
        "salesforce": 3, "hubspot": 3, "campaign": 2, "leads": 2,
        "revenue": 2, "b2b": 2, "b2c": 2, "growth": 2,
    },
    "IT Support": {
        "support": 2, "helpdesk": 3, "networking": 3, "troubleshooting": 3,
        "windows": 2, "active": 2, "directory": 2, "ticketing": 3,
        "hardware": 2, "sysadmin": 3, "it": 1,
    },
}


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from raw PDF bytes using pypdf."""
    if not pdf_bytes or not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Uploaded file is not a valid PDF document.")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(page_text)

    combined = "\n\n".join(pages).strip()
    if not combined:
        raise ValueError(
            "Could not extract readable text from this PDF. "
            "If it is a scanned image-only PDF, OCR is required."
        )
    return combined


def extract_resume_text(raw_bytes: bytes, filename: str) -> str:
    """Extract text from PDF or plain-text/Markdown resume bytes."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf" or raw_bytes.lstrip().startswith(b"%PDF"):
        return extract_pdf_text(raw_bytes)
    if ext in {".txt", ".md"}:
        decoded = raw_bytes.decode("utf-8", errors="replace").strip()
        if not decoded:
            raise ValueError("Uploaded resume text file is empty.")
        return decoded
    raise ValueError("Unsupported resume format. Please upload a .pdf, .txt, or .md file.")


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized searchable terms."""
    raw_tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9+#./-]*", text.lower())
    return [
        tok.strip(".,-")
        for tok in raw_tokens
        if len(tok.strip(".,-")) > 1 and tok.strip(".,-") not in STOPWORDS
    ]


def compute_term_freqs(text: str) -> dict[str, int]:
    """Compute term frequencies for BM25 indexing."""
    return dict(Counter(tokenize(text)))


def chunk_text(text: str, chunk_size: int = 550, overlap: int = 100) -> list[str]:
    """Split resume text into overlapping chunks preserving line boundaries."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current_lines and current_len + line_len > chunk_size:
            chunks.append("\n".join(current_lines))
            # Keep trailing lines up to overlap characters
            overlap_lines: list[str] = []
            overlap_len = 0
            for prev in reversed(current_lines):
                if overlap_len + len(prev) + 1 > overlap:
                    break
                overlap_lines.insert(0, prev)
                overlap_len += len(prev) + 1
            current_lines = overlap_lines
            current_len = overlap_len

        current_lines.append(line)
        current_len += line_len

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def score_chunks(query: str, chunks: list, top_k: int = 4) -> list[tuple[object, float]]:
    """Rank stored ResumeChunk rows against a query using BM25 + phrase boost."""
    if not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return [(c, 1.0) for c in chunks[:top_k]]

    doc_tfs: list[dict[str, int]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for chunk in chunks:
        tf = json.loads(chunk.term_freqs_json)
        doc_tfs.append(tf)
        doc_len = sum(tf.values()) or 1
        doc_lens.append(doc_len)
        for term in tf:
            df[term] += 1

    num_docs = len(chunks)
    avg_dl = sum(doc_lens) / num_docs
    k1 = 1.5
    b = 0.75
    query_lower = query.lower().strip()

    scored: list[tuple[object, float]] = []
    for idx, chunk in enumerate(chunks):
        tf = doc_tfs[idx]
        dl = doc_lens[idx]
        score = 0.0
        for q_tok in query_tokens:
            freq = tf.get(q_tok, 0)
            if freq == 0:
                continue
            n_df = df.get(q_tok, 0)
            idf = math.log(1.0 + (num_docs - n_df + 0.5) / (n_df + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        if len(query_lower) > 3 and query_lower in chunk.chunk_text.lower():
            score += 2.0

        scored.append((chunk, round(score, 4)))

    scored.sort(key=lambda item: (-item[1], item[0].chunk_index))
    top = scored[:top_k]
    if all(s == 0.0 for _, s in top):
        return [(c, 0.0) for c in chunks[:top_k]]
    return top


def rank_resumes_for_field(
    field_or_query: str,
    resumes: list,
    chunks_by_resume: dict[int, list],
    top_k: int = 5
) -> list[dict]:
    """
    Rank all stored resumes against a target field, skill set, or role
    using global BM25 chunk scoring plus department/keyword alignment.
    """
    all_chunks: list = []
    for resume in resumes:
        all_chunks.extend(chunks_by_resume.get(resume.id, []))

    if not all_chunks:
        return []

    scored_all = score_chunks(field_or_query, all_chunks, top_k=len(all_chunks))
    scores_by_resume: dict[int, list[tuple[object, float]]] = {}
    for chunk, score in scored_all:
        scores_by_resume.setdefault(chunk.resume_id, []).append((chunk, score))

    query_tokens = set(tokenize(field_or_query))
    query_lower = field_or_query.lower().strip()

    ranked_resumes: list[dict] = []
    for resume in resumes:
        chunk_pairs = scores_by_resume.get(resume.id, [])
        chunk_pairs.sort(key=lambda item: (-item[1], item[0].chunk_index))
        top_chunk_scores = [s for _, s in chunk_pairs[:2] if s > 0]
        base_score = sum(top_chunk_scores)

        # Boost if recommended department directly aligns with requested field
        dept_tokens = set(tokenize(resume.recommended_department or ""))
        overlap = len(query_tokens & dept_tokens)
        dept_bonus = overlap * 1.25
        if query_lower and query_lower in (resume.recommended_department or "").lower():
            dept_bonus += 2.0

        total_score = round(base_score + dept_bonus, 4)
        if total_score <= 0:
            continue

        ranked_resumes.append({
            "resume": resume,
            "match_score": total_score,
            "matching_excerpts": [
                {
                    "relevance_score": s,
                    "text": c.chunk_text
                }
                for c, s in chunk_pairs[:3]
                if s > 0
            ] or [
                {
                    "relevance_score": 0.0,
                    "text": c.chunk_text
                }
                for c, _ in chunk_pairs[:2]
            ]
        })

    ranked_resumes.sort(
        key=lambda item: (-item["match_score"], -item["resume"].id)
    )
    return ranked_resumes[:top_k]


def extract_candidate_info(text: str, filename: str) -> tuple[str | None, str | None]:
    """Extract candidate email and best-effort name from resume text."""
    email_match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text
    )
    email = email_match.group(0) if email_match else None

    skip_headers = {
        "resume", "curriculum vitae", "cv", "profile", "bio", "summary",
        "contact", "personal details", "objective",
    }
    name: str | None = None
    for raw_line in text.splitlines()[:12]:
        line = raw_line.strip(" -|:\t")
        if not line or len(line) < 2 or len(line) > 60:
            continue
        lower = line.lower()
        if lower in skip_headers or "@" in line or re.search(r"\d{5,}", line):
            continue
        if any(word in lower for word in ("http", "linkedin", "github", "phone", "address")):
            continue
        words = line.split()
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.'-]+$", w) for w in words):
            name = line
            break

    if not name:
        stem = Path(filename).stem
        cleaned = re.sub(r"[_-]+", " ", stem)
        cleaned = re.sub(r"\b(resume|cv)\b", "", cleaned, flags=re.IGNORECASE).strip()
        if len(cleaned) >= 2:
            name = cleaned.title()

    return name, email


def recommend_department(text: str) -> tuple[str, str]:
    """Determine the most suitable department from resume keywords."""
    tokens = Counter(tokenize(text))
    lower_text = text.lower()

    dept_scores: list[tuple[str, int, list[str]]] = []
    for dept, kw_weights in DEPARTMENT_KEYWORDS.items():
        score = 0
        matched: list[str] = []
        for kw, weight in kw_weights.items():
            if "/" in kw:
                if kw in lower_text:
                    score += weight * 2
                    matched.append(kw)
            else:
                count = tokens.get(kw, 0)
                if count > 0:
                    score += weight * min(count, 3)
                    matched.append(kw)
        dept_scores.append((dept, score, matched))

    dept_scores.sort(key=lambda x: x[1], reverse=True)
    best_dept, best_score, best_matches = dept_scores[0]

    if best_score == 0:
        return (
            "General Operations",
            "No specialized technical or domain keywords stood out strongly; General Operations is suggested as a starting fit."
        )

    highlights = ", ".join(best_matches[:6])
    return (
        best_dept,
        f"Matched skills/keywords for {best_dept}: {highlights}."
    )


def build_resume_summary(
    text: str,
    candidate_name: str | None,
    candidate_email: str | None,
    recommended_department: str,
    dept_reason: str
) -> str:
    """Build a concise summary from extracted resume text and department match."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    preview_lines = lines[:8]
    preview = " | ".join(preview_lines)
    if len(preview) > 500:
        preview = preview[:497] + "..."

    parts = [
        f"Candidate: {candidate_name or 'Unknown'}",
        f"Email: {candidate_email or 'Not found in resume'}",
        f"Recommended Department: {recommended_department}",
        f"Suitability Basis: {dept_reason}",
        f"Resume Highlights: {preview}",
    ]
    return "\n".join(parts)
