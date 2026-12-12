"""Multi-document RAG pipeline with ChromaDB and Gemini embeddings.

Implements:
- Gemini RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY embedding wrapper (models/gemini-embedding-001)
- Multi-PDF chunking and deduplicated ChromaDB indexing
- Per-paper balanced retrieval (`retrieve_across_papers`)
- Strict citation formatting: [Paper Title | File: doc_id | Page X | Section Y]
- Collection inventory and reset management
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import chromadb
from chromadb.config import Settings as ChromaSettings
from google import genai
from google.genai import types

from researchmate.config import settings
from researchmate.pdf import (
    ExtractedDocument,
    ExtractedPage,
    PaperChunk,
    chunk_extracted_document,
    extract_multiple_pdfs,
)

COLLECTION_NAME = "papercompare_papers"


class RAGError(Exception):
    """Base exception for RAG pipeline errors."""


class MissingAPIKeyError(RAGError):
    """Raised when the Gemini API key is missing."""


class EmbeddingError(RAGError):
    """Raised when embedding generation fails or times out."""


class RetrievalError(RAGError):
    """Raised when vector search fails."""


class GenerationError(RAGError):
    """Raised when LLM synthesis fails or times out."""


def format_citation(paper_title: str, doc_id: str, page: int, section: str) -> str:
    """Format a strict passage citation string."""
    title = (paper_title or doc_id or "Unknown Paper").strip()
    file_id = (doc_id or "unknown.pdf").strip()
    sec = (section or "General").strip()
    return f"[{title} | File: {file_id} | Page {int(page)} | Section {sec}]"


def format_short_citation(paper_title: str, page: int, section: str) -> str:
    """Format an inline finding citation string."""
    title = (paper_title or "Unknown Paper").strip()
    sec = (section or "General").strip()
    return f"[{title}, Page {int(page)}, Section {sec}]"


def format_actionable_error(exc: Exception, api_key: Optional[str] = None) -> str:
    """Format exceptions into clear diagnostic messages while redacting any API key."""
    msg = str(exc)
    key_to_mask = api_key or settings.gemini_api_key
    if key_to_mask and len(key_to_mask) > 4 and key_to_mask in msg:
        msg = msg.replace(key_to_mask, "[REDACTED_API_KEY]")

    msg_lower = msg.lower()

    if "api key is not configured" in msg_lower or "missingapikey" in msg_lower:
        return (
            "Gemini API key is required. Please enter your API key in the sidebar under "
            "'API Key Status', or set GEMINI_API_KEY in your .env file / Streamlit Secrets."
        )
    if any(
        kw in msg_lower
        for kw in (
            "api_key_invalid",
            "api key not valid",
            "unauthenticated",
            "401",
            "access_token_type_unsupported",
            "access_token",
        )
    ) or ("invalid_argument" in msg_lower and "key" in msg_lower):
        return (
            "Invalid Gemini API key (401 Unauthenticated). "
            "Please use a valid Google AI Studio API key starting with 'AIzaSy'."
        )
    if "permission_denied" in msg_lower or "403" in msg_lower:
        return (
            "Permission denied by Google AI Studio (403). "
            "Verify that your API key has access to Gemini models and active quota."
        )
    if any(kw in msg_lower for kw in ("deadline", "timed out", "timeout", "504")):
        return "Gemini request timed out (504). Please try submitting the request again."
    if any(kw in msg_lower for kw in ("resource_exhausted", "429", "quota")):
        return (
            "Gemini API rate limit or quota exceeded (429). "
            "Please wait a moment before retrying or check your Google AI Studio quota."
        )
    if "not found" in msg_lower or "404" in msg_lower:
        return "The requested Gemini model was not found or is unsupported for this API key."
    if any(
        kw in msg_lower
        for kw in ("dns", "nodename", "503", "connecterror", "connectionerror")
    ):
        return "Unable to connect to Google Gemini services. Verify your network connectivity."

    return f"Service error: {msg}"


class GeminiRetrievalEmbeddings:
    """Gemini embedding wrapper supporting RETRIEVAL_DOCUMENT and RETRIEVAL_QUERY."""

    def __init__(
        self,
        model: Optional[str] = None,
        google_api_key: Optional[str] = None,
        timeout: float = 60.0,
        batch_size: int = 50,
    ):
        raw_model = model or settings.gemini_embedding_model or "models/gemini-embedding-001"
        if not raw_model.startswith("models/"):
            raw_model = f"models/{raw_model}"

        key = google_api_key or settings.gemini_api_key
        if not key or key.strip() in ("", "your_api_key_here", "your_gemini_api_key_here", "replace-with-your-gemini-api-key"):
            raise MissingAPIKeyError(
                "Gemini API key is not configured. Please add GEMINI_API_KEY to .env or Streamlit Secrets."
            )

        self.model = raw_model
        self.google_api_key = key.strip()
        self.timeout = timeout
        self.batch_size = max(1, batch_size)
        http_options = types.HttpOptions(timeout=int(timeout * 1000)) if timeout else None
        self._client = genai.Client(api_key=self.google_api_key, http_options=http_options)

    def _embed_batch(self, contents: List[str], task_type: Optional[str]) -> List[List[float]]:
        candidate_models = [self.model]
        if self.model != "models/gemini-embedding-001":
            candidate_models.append("models/gemini-embedding-001")
        if self.model != "models/text-embedding-004":
            candidate_models.append("models/text-embedding-004")

        last_exc: Optional[Exception] = None
        for model_name in candidate_models:
            for t_type in ([task_type, None] if task_type else [None]):
                for attempt in range(4):
                    try:
                        config = types.EmbedContentConfig(task_type=t_type) if t_type else None
                        resp = self._client.models.embed_content(
                            model=model_name,
                            contents=contents,
                            config=config,
                        )
                        vectors = [list(e.values) for e in (resp.embeddings or [])]
                        if len(vectors) == len(contents):
                            return vectors
                        break
                    except Exception as exc:
                        last_exc = exc
                        err_str = str(exc).lower()
                        if any(
                            kw in err_str
                            for kw in (
                                "401",
                                "unauthenticated",
                                "api key not valid",
                                "api_key_invalid",
                                "403",
                                "permission_denied",
                            )
                        ):
                            raise EmbeddingError(format_actionable_error(exc, self.google_api_key)) from exc

                        if ("429" in err_str or "resource_exhausted" in err_str) and attempt < 3:
                            delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str)
                            wait_sec = float(delay_match.group(1)) + 2.0 if delay_match else 60.0
                            wait_sec = min(max(wait_sec, 10.0), 68.0)
                            time.sleep(wait_sec)
                            continue

                        if "429" in err_str or "resource_exhausted" in err_str:
                            raise EmbeddingError(format_actionable_error(exc, self.google_api_key)) from exc
                        break

        raise EmbeddingError(
            format_actionable_error(last_exc or RuntimeError("Empty embedding response"), self.google_api_key)
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed document chunks using RETRIEVAL_DOCUMENT task type in batches."""
        if not texts:
            return []
        all_vectors: List[List[float]] = []
        for idx in range(0, len(texts), self.batch_size):
            batch = texts[idx : idx + self.batch_size]
            all_vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return all_vectors

    def embed_query(self, text: str) -> List[float]:
        """Embed a search query using RETRIEVAL_QUERY task type."""
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]


def get_embedding_function(
    api_key: Optional[str] = None,
    timeout: float = 60.0,
) -> GeminiRetrievalEmbeddings:
    """Instantiate the default Gemini embedding wrapper."""
    key = api_key or settings.gemini_api_key
    if not key or key.strip() in ("", "your_api_key_here", "your_gemini_api_key_here", "replace-with-your-gemini-api-key"):
        raise MissingAPIKeyError(
            "Gemini API key is not configured. Please set GEMINI_API_KEY in .env, Streamlit Secrets, or the sidebar."
        )
    return GeminiRetrievalEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=key,
        timeout=timeout,
    )


def get_chroma_client(persist_dir: Optional[str] = None) -> chromadb.api.ClientAPI:
    """Create or return a ChromaDB PersistentClient with EphemeralClient fallback."""
    target_dir = persist_dir or settings.chroma_dir or "./chroma_db"
    try:
        os.makedirs(target_dir, exist_ok=True)
        return chromadb.PersistentClient(
            path=target_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    except Exception:
        return chromadb.EphemeralClient(
            settings=ChromaSettings(anonymized_telemetry=False)
        )


def get_collection(
    client: Optional[chromadb.api.ClientAPI] = None,
    collection_name: str = COLLECTION_NAME,
    persist_dir: Optional[str] = None,
) -> chromadb.Collection:
    """Initialize or load the ChromaDB cosine-similarity collection."""
    chroma_client = client or get_chroma_client(persist_dir=persist_dir)
    return chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def clear_collection(
    client: Optional[chromadb.api.ClientAPI] = None,
    collection_name: str = COLLECTION_NAME,
    persist_dir: Optional[str] = None,
    collection: Optional[chromadb.Collection] = None,
) -> chromadb.Collection:
    """Delete all items or recreate the ChromaDB collection to remove all indexed papers."""
    if collection is not None and client is None:
        existing = collection.get(include=[])
        ids = existing.get("ids") or []
        if ids:
            collection.delete(ids=ids)
        return collection

    chroma_client = client or get_chroma_client(persist_dir=persist_dir)
    try:
        chroma_client.delete_collection(name=collection_name)
    except Exception:
        pass
    return get_collection(client=chroma_client, collection_name=collection_name)


def get_collection_inventory(
    collection: Optional[chromadb.Collection] = None,
    client: Optional[chromadb.api.ClientAPI] = None,
    collection_name: str = COLLECTION_NAME,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return an accurate inventory of all currently indexed papers."""
    col = collection or get_collection(client=client, collection_name=collection_name)
    data = col.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    papers_by_id: Dict[str, Dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        doc_id = str(meta.get("doc_id") or meta.get("filename") or "unknown.pdf")
        paper_title = str(meta.get("paper_title") or doc_id)
        page_num = int(meta.get("page") or 0)
        stored_page_count = int(meta.get("page_count") or 0)

        if doc_id not in papers_by_id:
            papers_by_id[doc_id] = {
                "doc_id": doc_id,
                "paper_title": paper_title,
                "page_count": stored_page_count,
                "chunk_count": 0,
                "_max_page": 0,
            }

        entry = papers_by_id[doc_id]
        entry["chunk_count"] += 1
        entry["_max_page"] = max(entry["_max_page"], page_num)
        if stored_page_count > entry["page_count"]:
            entry["page_count"] = stored_page_count

    indexed_papers: List[Dict[str, Any]] = []
    for doc_id in sorted(papers_by_id.keys()):
        entry = papers_by_id[doc_id]
        page_count = entry["page_count"] or entry["_max_page"]
        indexed_papers.append(
            {
                "doc_id": entry["doc_id"],
                "paper_title": entry["paper_title"],
                "page_count": int(page_count),
                "chunk_count": int(entry["chunk_count"]),
            }
        )

    return {"indexed_papers": indexed_papers}


def index_extracted_documents(
    documents: Sequence[ExtractedDocument],
    collection: Optional[chromadb.Collection] = None,
    embedding_function: Optional[Any] = None,
    force_reindex: bool = False,
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
    on_progress: Optional[Callable[[str, str, float], None]] = None,
) -> Dict[str, Any]:
    """Chunk, embed, and store multiple ExtractedDocument objects in ChromaDB."""
    if not documents:
        raise RAGError("No extracted PDF documents provided for indexing.")

    col = collection or get_collection()
    ef = embedding_function or get_embedding_function()
    t0 = time.perf_counter()

    def report(stage: str, message: str) -> None:
        if on_progress:
            on_progress(stage, message, time.perf_counter() - t0)

    indexed_papers: List[Dict[str, Any]] = []
    total_chunks_added = 0
    skipped_papers = 0

    for idx, doc in enumerate(documents, start=1):
        report("chunking", f"[{idx}/{len(documents)}] Chunking '{doc.doc_id}'...")
        chunks: List[PaperChunk] = chunk_extracted_document(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise RAGError(f"No readable text chunks produced for '{doc.doc_id}'.")

        expected_ids = [c.chunk_id for c in chunks]
        existing = col.get(where={"doc_id": doc.doc_id}, include=[])
        existing_ids: Set[str] = set(existing.get("ids") or [])

        if not force_reindex and existing_ids == set(expected_ids):
            skipped_papers += 1
            report(
                "skip",
                f"[{idx}/{len(documents)}] '{doc.doc_id}' already indexed ({len(chunks)} chunks).",
            )
            indexed_papers.append(
                {
                    "doc_id": doc.doc_id,
                    "paper_title": doc.paper_title,
                    "page_count": doc.page_count,
                    "chunk_count": len(chunks),
                    "status": "cached",
                }
            )
            continue

        if existing_ids:
            col.delete(ids=list(existing_ids))

        report(
            "embedding",
            f"[{idx}/{len(documents)}] Embedding {len(chunks)} chunks for '{doc.doc_id}'...",
        )
        texts = [c.text for c in chunks]
        metadatas = [c.to_metadata() for c in chunks]
        try:
            vectors = ef.embed_documents(texts)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(format_actionable_error(exc)) from exc

        col.add(
            ids=expected_ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=vectors,
        )
        total_chunks_added += len(chunks)
        indexed_papers.append(
            {
                "doc_id": doc.doc_id,
                "paper_title": doc.paper_title,
                "page_count": doc.page_count,
                "chunk_count": len(chunks),
                "status": "indexed",
            }
        )

    report("complete", f"Indexed {len(documents)} papers in {time.perf_counter() - t0:.1f}s.")
    return {
        "papers": indexed_papers,
        "total_chunks_added": total_chunks_added,
        "skipped_papers": skipped_papers,
    }


def index_papers(
    files: Sequence[Union[Tuple[str, Union[bytes, str]], Any]],
    collection: Optional[chromadb.Collection] = None,
    embedding_function: Optional[Any] = None,
    force_reindex: bool = False,
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
    on_progress: Optional[Callable[[str, str, float], None]] = None,
) -> Dict[str, Any]:
    """Extract and index multiple PDF files into ChromaDB."""
    extracted_docs = extract_multiple_pdfs(files)
    return index_extracted_documents(
        documents=extracted_docs,
        collection=collection,
        embedding_function=embedding_function,
        force_reindex=force_reindex,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        on_progress=on_progress,
    )


def retrieve_across_papers(
    query: str,
    top_k_per_paper: int = 4,
    collection: Optional[chromadb.Collection] = None,
    embedding_function: Optional[Any] = None,
    doc_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Retrieve balanced evidence across every indexed paper in ChromaDB.

    Queries ChromaDB separately for each indexed `doc_id` up to `top_k_per_paper`
    so long papers never crowd out shorter papers, deduplicates by `chunk_id`,
    and attaches strict source citations.
    """
    if not query or not query.strip():
        return []

    col = collection or get_collection()
    inventory = get_collection_inventory(collection=col)["indexed_papers"]
    if not inventory:
        return []

    chunk_counts = {item["doc_id"]: item["chunk_count"] for item in inventory}
    target_doc_ids = (
        [d for d in doc_ids if d in chunk_counts]
        if doc_ids is not None
        else [item["doc_id"] for item in inventory]
    )
    if not target_doc_ids:
        return []

    ef = embedding_function or get_embedding_function()
    try:
        query_vector = ef.embed_query(query.strip())
    except EmbeddingError:
        raise
    except Exception as exc:
        raise RetrievalError(f"Failed to embed retrieval query: {format_actionable_error(exc)}") from exc

    results: List[Dict[str, Any]] = []
    seen_chunk_ids: Set[str] = set()

    for doc_id in target_doc_ids:
        available = chunk_counts.get(doc_id, 0)
        if available <= 0:
            continue
        n_results = min(max(1, int(top_k_per_paper)), available)

        try:
            raw = col.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                where={"doc_id": doc_id},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RetrievalError(
                f"Vector retrieval failed for '{doc_id}': {format_actionable_error(exc)}"
            ) from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        for idx, text in enumerate(docs_list):
            meta = metas_list[idx] if idx < len(metas_list) and metas_list[idx] else {}
            chunk_id = str(meta.get("chunk_id") or (ids_list[idx] if idx < len(ids_list) else f"{doc_id}_{idx}"))
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            paper_title = str(meta.get("paper_title") or doc_id)
            page = int(meta.get("page") or 1)
            section = str(meta.get("section") or "General")
            dist = float(dists_list[idx]) if idx < len(dists_list) and dists_list[idx] is not None else 1.0
            score = round(max(0.0, 1.0 - dist), 4)

            results.append(
                {
                    "doc_id": doc_id,
                    "paper_title": paper_title,
                    "page": page,
                    "section": section,
                    "chunk_id": chunk_id,
                    "text": text,
                    "score": score,
                    "citation": format_citation(paper_title, doc_id, page, section),
                }
            )

    return results


def format_evidence_for_prompt(evidence: Sequence[Dict[str, Any]]) -> str:
    """Format structured retrieved evidence records for LLM prompts."""
    if not evidence:
        return ""
    blocks = []
    for item in evidence:
        citation = item.get("citation") or format_citation(
            item.get("paper_title", ""),
            item.get("doc_id", ""),
            item.get("page", 1),
            item.get("section", "General"),
        )
        score = item.get("score", 0.0)
        blocks.append(f"{citation} (relevance={score:.3f})\n{item.get('text', '').strip()}")
    return "\n\n---\n\n".join(blocks)


def split_pages_into_chunks(
    pages: List[ExtractedPage],
    filename: str,
    paper_title: Optional[str] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
) -> List[PaperChunk]:
    """Compatibility helper to chunk ExtractedPage objects into PaperChunk instances."""
    doc = ExtractedDocument(
        doc_id=os.path.basename(filename) or "document.pdf",
        paper_title=paper_title or os.path.splitext(os.path.basename(filename))[0],
        page_count=len(pages),
        pages=pages,
    )
    return chunk_extracted_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
