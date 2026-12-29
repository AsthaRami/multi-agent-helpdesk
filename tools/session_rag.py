"""In-memory per-session PDF ingestion and Hybrid RAG (FAISS + BM25 + RRF).

Allows users to upload PDFs directly in Streamlit (strictly capped at 50 pages)
and query them in isolated `st.session_state` memory without running `ingest.py`.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv

MAX_UPLOAD_PAGES = 50
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 40
EMBED_BATCH_SIZE = 32
EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_RRF_K = 60
NOT_FOUND_SENTINEL = "I could not find this information in the provided documents."

_LOCAL_PROJECT_DIR = Path(__file__).resolve().parents[1]
_RAG_REPO_DIR = Path(__file__).resolve().parents[2] / "hybrid-policy-rag"
_UPLOADED_STORE_DIR = _LOCAL_PROJECT_DIR / "uploaded_docs"

_CITATION_PATTERN = re.compile(r"\(([^()]+?\.pdf)\s*,\s*Page\s*(\d+)\)", re.IGNORECASE)
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if",
    "in", "into", "is", "it", "no", "not", "of", "on", "or", "such", "that",
    "the", "their", "then", "there", "these", "they", "this", "to", "was",
    "will", "with", "from", "have", "has", "had", "been", "were", "can",
    "could", "would", "should", "may", "might", "must", "shall", "do", "does",
    "did", "about", "what", "which", "who", "when", "where", "why", "how",
})


def _load_env_files() -> None:
    local_env = _LOCAL_PROJECT_DIR / ".env"
    if local_env.is_file():
        load_dotenv(dotenv_path=local_env, override=False)

    rag_env = _RAG_REPO_DIR / ".env"
    if rag_env.is_file():
        load_dotenv(dotenv_path=rag_env, override=False)


def _tokenize(text: str) -> List[str]:
    tokens = _TOKEN_PATTERN.findall((text or "").lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered if filtered else tokens


def _clean_text(raw_text: str) -> str:
    text = (raw_text or "").replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping character windows aligned to whitespace when possible."""
    cleaned = _clean_text(text)
    if len(cleaned) < MIN_CHUNK_CHARS:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            break_pos = cleaned.rfind(" ", start + int(chunk_size * 0.6), end)
            if break_pos > start:
                end = break_pos

        piece = cleaned[start:end].strip()
        if len(piece) >= MIN_CHUNK_CHARS:
            chunks.append(piece)

        if end >= total_len:
            break
        start = max(start + 1, end - overlap)

    return chunks


def _extract_citations(text: str) -> List[Dict[str, Any]]:
    seen = set()
    citations: List[Dict[str, Any]] = []
    for match in _CITATION_PATTERN.finditer(text or ""):
        source = match.group(1).strip()
        page = int(match.group(2))
        key = (source.lower(), page)
        if key not in seen:
            seen.add(key)
            citations.append({"source": source, "page": page})
    return citations


def validate_uploaded_pdfs(
    uploaded_files: List[Any],
    max_pages: int = MAX_UPLOAD_PAGES,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Inspect uploaded PDFs and enforce the strict maximum page limit.

    Returns:
        (valid_files, error_messages)
        Each item in `valid_files` has keys: name, bytes, page_count.
    """
    from pypdf import PdfReader

    valid_files: List[Dict[str, Any]] = []
    errors: List[str] = []
    total_pages = 0

    for uploaded in uploaded_files:
        name = str(getattr(uploaded, "name", "uploaded.pdf"))
        raw_bytes = uploaded.getvalue()
        if not raw_bytes:
            errors.append(f"'{name}' is empty and could not be indexed.")
            continue

        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            page_count = len(reader.pages)
        except Exception as exc:
            errors.append(f"Could not read '{name}': {type(exc).__name__}.")
            continue

        if page_count == 0:
            errors.append(f"'{name}' has 0 pages and could not be indexed.")
            continue

        if page_count > max_pages:
            errors.append(
                f"Maximum {max_pages} pages allowed. Please upload a smaller PDF. "
                f"({name}: {page_count} pages)"
            )
            continue

        if total_pages + page_count > max_pages:
            errors.append(
                f"Maximum {max_pages} pages allowed. Please upload a smaller PDF. "
                f"(Combined total would be {total_pages + page_count} pages including '{name}'.)"
            )
            continue

        total_pages += page_count
        valid_files.append({
            "name": name,
            "bytes": raw_bytes,
            "page_count": page_count,
        })

    return valid_files, errors


def build_session_index(
    files_info: List[Dict[str, Any]],
    progress_callback: Optional[Callable[[float, str], None]] = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Extract, chunk, embed, and build an in-memory FAISS + BM25 index.

    Returns:
        (session_index_or_none, warning_messages)
    """
    _load_env_files()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError(
            "GEMINI_API_KEY is required to index uploaded PDFs. Add it to your `.env` file and restart."
        )

    import faiss
    import numpy as np
    from google import genai
    from pypdf import PdfReader
    from rank_bm25 import BM25Okapi

    warnings: List[str] = []
    chunks: List[Dict[str, Any]] = []
    documents: List[Dict[str, Any]] = []

    if progress_callback:
        progress_callback(0.05, "Extracting text from PDFs...")

    total_files = len(files_info)
    for file_idx, info in enumerate(files_info, start=1):
        name = str(info["name"])
        raw_bytes = info["bytes"]
        page_count = int(info["page_count"])

        reader = PdfReader(io.BytesIO(raw_bytes))
        total_extracted_chars = 0
        file_chunks = 0

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = _clean_text(page.extract_text() or "")
            except Exception:
                page_text = ""

            total_extracted_chars += len(page_text)
            for piece in _chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
                chunk_idx = len(chunks)
                chunks.append({
                    "chunk_id": f"session_{Path(name).stem}_p{page_num}_c{chunk_idx + 1}",
                    "source": name,
                    "page": page_num,
                    "text": piece,
                })
                file_chunks += 1

        # Detect scanned / image-only PDFs with near-zero selectable text
        avg_chars = total_extracted_chars / max(page_count, 1)
        if total_extracted_chars < 40 or avg_chars < 20:
            warnings.append(
                f"'{name}' appears to be scanned or image-based (very little selectable text extracted). "
                "OCR is required to index image-only PDFs."
            )

        if file_chunks > 0:
            documents.append({
                "name": name,
                "pages": page_count,
                "chunks": file_chunks,
                "origin": "uploaded",
            })

        if progress_callback:
            extract_frac = 0.05 + 0.25 * (file_idx / max(total_files, 1))
            progress_callback(extract_frac, f"Extracted {file_idx}/{total_files} PDF(s)...")

    if not chunks:
        return None, warnings

    # Generate embeddings in batches with progress feedback
    client = genai.Client(api_key=gemini_key)
    all_vectors: List[List[float]] = []
    texts = [c["text"] for c in chunks]
    total_chunks = len(texts)

    for batch_start in range(0, total_chunks, EMBED_BATCH_SIZE):
        batch = texts[batch_start: batch_start + EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
        )
        for emb in response.embeddings:
            all_vectors.append(list(emb.values))

        if progress_callback:
            done = min(batch_start + len(batch), total_chunks)
            embed_frac = 0.30 + 0.60 * (done / total_chunks)
            progress_callback(embed_frac, f"Generating embeddings ({done}/{total_chunks} chunks)...")

    if progress_callback:
        progress_callback(0.95, "Building in-memory FAISS & BM25 index...")

    matrix = np.array(all_vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    faiss_index = faiss.IndexFlatIP(matrix.shape[1])
    faiss_index.add(matrix)

    tokenized_corpus = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    session_index: Dict[str, Any] = {
        "faiss_index": faiss_index,
        "bm25": bm25,
        "chunks": chunks,
        "embeddings": matrix,
        "documents": documents,
        "embedding_model": EMBEDDING_MODEL,
        "total_pages": sum(d["pages"] for d in documents),
        "total_chunks": len(chunks),
    }

    if progress_callback:
        progress_callback(1.0, "Indexing complete.")

    return session_index, warnings


def query_session_rag(
    query: str,
    session_index: Dict[str, Any],
    top_k: int = 6,
    rrf_k: int = DEFAULT_RRF_K,
    alpha: float = 0.5,
) -> Dict[str, Any]:
    """Run Hybrid Search (FAISS + BM25 + RRF) + Groq generation on the session index."""
    t_start = time.perf_counter()
    _load_env_files()

    chunks: List[Dict[str, Any]] = session_index.get("chunks") or []
    faiss_index = session_index.get("faiss_index")
    bm25 = session_index.get("bm25")

    if not chunks or faiss_index is None or bm25 is None:
        return {
            "query": query,
            "answer": NOT_FOUND_SENTINEL,
            "grounded": False,
            "citations": [],
            "latency_sec": round(time.perf_counter() - t_start, 4),
            "source": "session-uploaded-pdf",
        }

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not gemini_key or not groq_key:
        raise RuntimeError(
            "Both GEMINI_API_KEY and GROQ_API_KEY are required to query uploaded PDFs."
        )

    import faiss
    import numpy as np
    from google import genai
    from groq import Groq

    total = len(chunks)
    pool_k = min(max(top_k * 3, 12), total)

    # A. FAISS semantic search
    genai_client = genai.Client(api_key=gemini_key)
    emb_res = genai_client.models.embed_content(
        model=session_index.get("embedding_model", EMBEDDING_MODEL),
        contents=query,
    )
    q_vec = np.array([emb_res.embeddings[0].values], dtype="float32")
    faiss.normalize_L2(q_vec)
    raw_scores, raw_indices = faiss_index.search(q_vec, pool_k)

    faiss_ranks: Dict[int, int] = {}
    rank_c = 1
    for idx in raw_indices[0].tolist():
        if idx == -1 or idx >= total:
            continue
        faiss_ranks[idx] = rank_c
        rank_c += 1

    # B. BM25 lexical search
    q_tokens = _tokenize(query)
    bm25_all = bm25.get_scores(q_tokens)
    sorted_bm25 = np.argsort(bm25_all)[::-1]
    bm25_ranks: Dict[int, int] = {}
    bm25_scores: Dict[int, float] = {}
    rank_c = 1
    for idx in sorted_bm25.tolist():
        score = float(bm25_all[idx])
        if score <= 0.0 and rank_c > top_k:
            break
        bm25_ranks[idx] = rank_c
        bm25_scores[idx] = score
        rank_c += 1
        if rank_c > pool_k:
            break

    # C. Weighted Reciprocal Rank Fusion
    rrf_scores: Dict[int, float] = {}
    for idx in set(faiss_ranks) | set(bm25_ranks):
        val = 0.0
        if idx in faiss_ranks:
            val += alpha / (rrf_k + faiss_ranks[idx])
        if idx in bm25_ranks and bm25_scores.get(idx, 0.0) > 0.0:
            val += (1.0 - alpha) / (rrf_k + bm25_ranks[idx])
        if val > 0.0:
            rrf_scores[idx] = val

    ordered = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    sources: List[Dict[str, Any]] = []
    seen_chunks = set()
    for idx in ordered:
        raw_chunk = chunks[idx]
        norm_text = " ".join(str(raw_chunk.get("text", "")).split()).lower()
        dedup_key = (
            str(raw_chunk.get("source", "")).lower(),
            int(raw_chunk.get("page", 0)),
            norm_text,
        )
        if dedup_key in seen_chunks:
            continue
        seen_chunks.add(dedup_key)

        item = dict(raw_chunk)
        item["rrf_score"] = round(rrf_scores[idx], 5)
        sources.append(item)
        if len(sources) >= top_k:
            break

    if not sources:
        return {
            "query": query,
            "answer": NOT_FOUND_SENTINEL,
            "grounded": False,
            "citations": [],
            "chunk_previews": [],
            "latency_sec": round(time.perf_counter() - t_start, 4),
            "source": "session-uploaded-pdf",
        }

    # Build concise debug previews (first 100 chars) and log to terminal
    chunk_previews: List[Dict[str, Any]] = []
    for c in sources:
        compact_text = " ".join(str(c.get("text", "")).split())
        preview = compact_text[:100]
        chunk_previews.append({
            "source": c["source"],
            "page": c["page"],
            "chars": len(str(c.get("text", ""))),
            "preview": preview,
        })
        print(
            f"[session-rag] retrieved {c['source']} p.{c['page']} "
            f"({len(str(c.get('text', '')))} chars): {preview!r}"
        )

    context_text = "\n\n".join(
        f"[Source {i}: {c['source']} | Page {c['page']}]\n{c['text']}"
        for i, c in enumerate(sources, start=1)
    )

    system_prompt = (
        "You are a helpful, citation-grounded Document & Operations Assistant. "
        "Answer the user's question using the provided documents "
        "(knowledge base or user-uploaded PDF).\n"
        "Rules:\n"
        "1. Answer clearly using any relevant facts found in the retrieved chunks, "
        "even if the document is a report, resume, notice, or handbook rather than a formal policy.\n"
        "2. Every factual claim must include an exact inline citation formatted as "
        "(filename.pdf, Page X) matching the source labels in the context.\n"
        "3. Use clean Markdown formatting (headings, short paragraphs, or bullet points) for a complete, readable answer. "
        "Do NOT use raw HTML tags like `<br>` inside Markdown tables. Use clean bullet lists or concise comma-separated text inside cells, or prefer structured Markdown headings + bullet points instead of wide multi-column tables.\n"
        "4. Never invent facts, numbers, dates, or procedures not present in the context.\n"
        f"5. Only respond with '{NOT_FOUND_SENTINEL}' if the chunks truly do not contain the answer."
    )

    groq_client = Groq(api_key=groq_key)
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    completion = groq_client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        max_tokens=2048,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"},
        ],
    )
    answer = (completion.choices[0].message.content or "").strip()
    citations_parsed = _extract_citations(answer)
    is_refusal = NOT_FOUND_SENTINEL.lower() in answer.lower()
    grounded = (not is_refusal) and len(citations_parsed) > 0

    return {
        "query": query,
        "answer": answer,
        "grounded": grounded,
        "citations": [
            {
                "source": s["source"],
                "page": s["page"],
                "rrf_score": float(s.get("rrf_score") or 0.0),
            }
            for s in sources
        ],
        "chunk_previews": chunk_previews,
        "latency_sec": round(time.perf_counter() - t_start, 2),
        "source": "session-uploaded-pdf",
    }


def _rebuild_from_chunks_and_embeddings(
    chunks: List[Dict[str, Any]],
    embeddings: Any,
    documents: List[Dict[str, Any]],
    embedding_model: str = EMBEDDING_MODEL,
) -> Optional[Dict[str, Any]]:
    """Rebuild FAISS + BM25 indexes directly from stored chunk records and vectors."""
    if not chunks or not documents:
        return None

    import faiss
    import numpy as np
    from rank_bm25 import BM25Okapi

    matrix = np.asarray(embeddings, dtype="float32")
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
        return None

    faiss.normalize_L2(matrix)
    faiss_index = faiss.IndexFlatIP(matrix.shape[1])
    faiss_index.add(matrix)

    tokenized_corpus = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    return {
        "faiss_index": faiss_index,
        "bm25": bm25,
        "chunks": chunks,
        "embeddings": matrix,
        "documents": documents,
        "embedding_model": embedding_model,
        "total_pages": sum(int(d.get("pages", 0)) for d in documents),
        "total_chunks": len(chunks),
    }


def save_persisted_index(session_index: Optional[Dict[str, Any]]) -> None:
    """Persist uploaded PDF index locally so documents survive browser refreshes."""
    if not session_index or not session_index.get("chunks") or not session_index.get("documents"):
        clear_persisted_index()
        return

    import faiss
    import numpy as np

    _UPLOADED_STORE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(session_index["faiss_index"], str(_UPLOADED_STORE_DIR / "faiss.index"))
    with open(_UPLOADED_STORE_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(session_index["chunks"], f)
    with open(_UPLOADED_STORE_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(session_index["bm25"], f)

    embeddings = session_index.get("embeddings")
    if embeddings is not None:
        np.save(str(_UPLOADED_STORE_DIR / "embeddings.npy"), np.asarray(embeddings, dtype="float32"))

    manifest = {
        "documents": session_index["documents"],
        "embedding_model": session_index.get("embedding_model", EMBEDDING_MODEL),
        "total_pages": int(session_index.get("total_pages", 0)),
        "total_chunks": int(session_index.get("total_chunks", 0)),
    }
    (_UPLOADED_STORE_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_persisted_index() -> Optional[Dict[str, Any]]:
    """Load persisted uploaded PDF index from disk if present."""
    manifest_path = _UPLOADED_STORE_DIR / "manifest.json"
    faiss_path = _UPLOADED_STORE_DIR / "faiss.index"
    chunks_path = _UPLOADED_STORE_DIR / "chunks.pkl"
    bm25_path = _UPLOADED_STORE_DIR / "bm25.pkl"
    emb_path = _UPLOADED_STORE_DIR / "embeddings.npy"

    if not all(p.is_file() for p in (manifest_path, faiss_path, chunks_path, bm25_path)):
        return None

    try:
        import faiss
        import numpy as np

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        documents = list(manifest.get("documents") or [])
        if not documents:
            return None

        faiss_index = faiss.read_index(str(faiss_path))
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        with open(bm25_path, "rb") as f:
            bm25 = pickle.load(f)

        embeddings = np.load(str(emb_path)) if emb_path.is_file() else None
        return {
            "faiss_index": faiss_index,
            "bm25": bm25,
            "chunks": chunks,
            "embeddings": embeddings,
            "documents": documents,
            "embedding_model": manifest.get("embedding_model", EMBEDDING_MODEL),
            "total_pages": int(manifest.get("total_pages", sum(int(d.get("pages", 0)) for d in documents))),
            "total_chunks": len(chunks),
        }
    except Exception:
        return None


def clear_persisted_index() -> None:
    """Remove persisted uploaded PDF index files from disk."""
    if _UPLOADED_STORE_DIR.exists():
        shutil.rmtree(_UPLOADED_STORE_DIR, ignore_errors=True)


def merge_session_indexes(
    existing: Optional[Dict[str, Any]],
    new_index: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge newly indexed PDFs into the existing uploaded index (replacing matching names)."""
    if (
        not existing
        or not existing.get("chunks")
        or existing.get("embeddings") is None
    ):
        return new_index

    import numpy as np

    new_names = {str(d.get("name", "")) for d in new_index.get("documents") or []}

    keep_indices = [
        i for i, c in enumerate(existing["chunks"])
        if str(c.get("source", "")) not in new_names
    ]
    kept_chunks = [existing["chunks"][i] for i in keep_indices]
    kept_docs = [
        d for d in (existing.get("documents") or [])
        if str(d.get("name", "")) not in new_names
    ]

    if not kept_chunks:
        return new_index

    kept_emb = np.asarray(existing["embeddings"], dtype="float32")[keep_indices]
    new_emb = np.asarray(new_index["embeddings"], dtype="float32")
    if kept_emb.shape[1] != new_emb.shape[1]:
        return new_index

    merged_chunks = kept_chunks + list(new_index["chunks"])
    merged_docs = kept_docs + list(new_index["documents"])
    merged_emb = np.vstack([kept_emb, new_emb])

    rebuilt = _rebuild_from_chunks_and_embeddings(
        merged_chunks,
        merged_emb,
        merged_docs,
        embedding_model=new_index.get("embedding_model", EMBEDDING_MODEL),
    )
    return rebuilt if rebuilt is not None else new_index


def remove_document_from_index(
    session_index: Optional[Dict[str, Any]],
    doc_name: str,
) -> Optional[Dict[str, Any]]:
    """Remove a single uploaded PDF by filename and rebuild FAISS + BM25 locally."""
    if not session_index or not session_index.get("chunks"):
        clear_persisted_index()
        return None

    import numpy as np

    remaining_docs = [
        d for d in (session_index.get("documents") or [])
        if str(d.get("name", "")) != doc_name
    ]
    keep_indices = [
        i for i, c in enumerate(session_index["chunks"])
        if str(c.get("source", "")) != doc_name
    ]

    if not remaining_docs or not keep_indices:
        clear_persisted_index()
        return None

    embeddings = session_index.get("embeddings")
    if embeddings is None:
        # Cannot slice FAISS index cleanly without stored embeddings; clear safely.
        clear_persisted_index()
        return None

    kept_chunks = [session_index["chunks"][i] for i in keep_indices]
    kept_emb = np.asarray(embeddings, dtype="float32")[keep_indices]

    rebuilt = _rebuild_from_chunks_and_embeddings(
        kept_chunks,
        kept_emb,
        remaining_docs,
        embedding_model=session_index.get("embedding_model", EMBEDDING_MODEL),
    )
    if rebuilt is None:
        clear_persisted_index()
        return None

    save_persisted_index(rebuilt)
    return rebuilt


def list_default_kb_documents() -> List[Dict[str, Any]]:
    """List default `hybrid-policy-rag` PDF filenames and page counts if available."""
    chunks_path = _RAG_REPO_DIR / "storage" / "chunks.pkl"
    if not chunks_path.is_file():
        return []

    try:
        with open(chunks_path, "rb") as f:
            raw_chunks = pickle.load(f)
    except Exception:
        return []

    pages_by_doc: Dict[str, set[int]] = {}
    chunks_by_doc: Dict[str, int] = {}
    for c in raw_chunks:
        src = str(c.get("source", "unknown.pdf"))
        page = int(c.get("page", 1))
        pages_by_doc.setdefault(src, set()).add(page)
        chunks_by_doc[src] = chunks_by_doc.get(src, 0) + 1

    return [
        {
            "name": name,
            "pages": len(pages),
            "chunks": chunks_by_doc.get(name, 0),
            "origin": "default",
        }
        for name, pages in sorted(pages_by_doc.items())
    ]
