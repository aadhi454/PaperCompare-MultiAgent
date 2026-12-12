# PaperCompare AI — Multi-Agent Research Paper Comparison Assistant

**PaperCompare AI** is a stateful multi-agent Retrieval-Augmented Generation (RAG) system built with **LangGraph**, **Google Gemini**, **ChromaDB**, **PyMuPDF**, **Pydantic**, and **Streamlit**. It enables researchers, students, and reviewers to upload multiple academic PDFs simultaneously, retrieve balanced evidence across every paper, synthesize structured cross-paper comparisons with exact citations, detect incomparable experimental setups, self-correct unsupported claims, and escalate missing or contradictory evidence for human review.

- **Developer:** Salagundi Adikeshava Reddy
- **Roll Number:** `1CR24AD106`
- **GitHub:** [`aadhi454`](https://github.com/aadhi454)
- **Repository:** `https://github.com/aadhi454/PaperCompare-MultiAgent.git`
- **Live App (Streamlit Cloud):** https://papercompare-multiagent.streamlit.app/

---

## 1. Project Overview

Single-paper QA assistants fail when comparing multiple research papers side by side:
- Long papers crowd out shorter papers in naive top-k vector search.
- LLMs frequently mix directly reported benchmark metrics with interpretive commentary.
- Metrics from incompatible datasets, backbones, or evaluation protocols (e.g., Exact Match on Natural Questions vs. nDCG@10 on TREC DL19) are wrongly ranked against one another.
- Models tend to hallucinate missing measurements (such as hardware-specific latency or training CO₂ emissions) instead of refusing to fabricate.

**PaperCompare AI** solves these problems through a **three-agent LangGraph pipeline** backed by **per-paper balanced ChromaDB retrieval** and **automated verification with self-correction and human-review escalation**.

### Core Capabilities
- **Multi-PDF Ingestion:** Simultaneous extraction of multiple academic PDFs using PyMuPDF with 1-based page numbers, automatic title extraction, and academic section detection (`Abstract`, `Introduction`, `Methodology`, `Experiments`, `Results`, `Limitations`, etc.).
- **Balanced Multi-Paper Retrieval:** `retrieve_across_papers(query, top_k_per_paper=4)` queries ChromaDB separately per `doc_id` so every uploaded paper receives fair representation.
- **Strict Evidence Separation:** Distinguishes **Published Findings** (with `[Paper Title | Page X | Section Y]` badges) from **Analytical Interpretation**, **Incomparable Results**, and the **Cross-Paper Comparison Matrix**.
- **Self-Correction & Escalation:** The Verification Agent audits every claim and citation, routes flawed drafts back to the Analysis Agent (up to 2 automatic revisions), and escalates missing or contradictory evidence to a **Human Review Escalation Panel**.
- **Violet Cosmos UI:** Dark obsidian/violet Streamlit research workspace with live agent traces, revision loop indicators, one-click demonstration queries, and reviewer note persistence.

---

## 2. Agent Roles and Responsibilities

| Agent | Role | Inputs | Responsibilities | Outputs & Routing |
| :--- | :--- | :--- | :--- | :--- |
| **1. Retrieval Agent** | Research Evidence Retrieval Specialist | `user_query`, `indexed_papers` | Decomposes `user_query` into 2–4 focused sub-queries, runs balanced per-paper ChromaDB queries, deduplicates by `chunk_id`, and computes per-paper coverage. | `sub_queries`, `retrieved_evidence`, `evidence_coverage`, trace entry -> **Analysis Agent** |
| **2. Analysis Agent** | Cross-Paper Research Analysis Specialist | `user_query`, `retrieved_evidence`, `revision_count`, `reviewer_feedback` | Synthesizes grounded `published_findings`, `analytical_interpretation`, `incomparable_results`, and `comparison_matrix` using Pydantic validation; revises flagged claims on retry. | `draft_analysis`, trace entry -> **Verification Agent** |
| **3. Verification Agent** | Independent Research Evidence Auditor | `user_query`, `draft_analysis`, `retrieved_evidence`, `revision_count` | Programmatically checks cited papers/pages against `retrieved_evidence` and audits claims, numbers, metrics, missing measurements, and contradictions. | `verification_report`, `needs_human_review`, `escalation_message` -> `approved` / `needs_revision` / `escalate_human_review` |

---

## 3. Multi-Document RAG Pipeline

1. **PDF Extraction (`researchmate/pdf.py`):**
   - Uses `pymupdf` (`fitz`) to extract text page by page with **1-based page numbering**.
   - Resolves each paper's title from PDF metadata or first-page typography.
   - Tracks academic section headings across pages (`Abstract`, numbered headings like `1. Introduction`, `3.2 Training Details`, `Experiments`, `Conclusion`, `Appendix`).
2. **Section-Aware Chunking (`chunk_extracted_document`):**
   - Splits text along natural boundaries with configurable overlap (`chunk_size=1000`, `chunk_overlap=180`).
   - Attaches structured metadata to every chunk:
     ```python
     {
         "doc_id": filename,
         "paper_title": paper_title,
         "page": page_num,
         "section": section_name,
         "chunk_id": unique_id
     }
     ```
3. **Embeddings & Indexing (`researchmate/rag.py`):**
   - Uses Google Gemini Embeddings (`models/gemini-embedding-001`) with `RETRIEVAL_DOCUMENT` for indexing and `RETRIEVAL_QUERY` for search.
   - Stores vectors and metadata in ChromaDB (`hnsw:space="cosine"`), skipping already-verified papers and purging incomplete partial indexes before re-embedding.
4. **Balanced Per-Paper Retrieval (`retrieve_across_papers`):**
   - Identifies every indexed `doc_id` in the collection inventory.
   - Queries ChromaDB separately for each `doc_id` (`where={"doc_id": doc_id}`) up to `top_k_per_paper=4`.
   - Deduplicates by `chunk_id` and formats strict passage citations:
     ```text
     [Paper Title | File: doc_id | Page X | Section Y]
     ```

---

## 4. Architecture and Workflow Diagram

### Mermaid Workflow

```mermaid
flowchart TD
    U[User Comparison Query] --> R[Agent 1: Retrieval Agent<br/>Sub-query Decomposition & Per-Paper ChromaDB Search]
    R --> A[Agent 2: Analysis Agent<br/>Findings, Interpretation, Incomparability & Matrix]
    A --> V[Agent 3: Verification Agent<br/>Deterministic & LLM Evidence Audit]
    V -->|approved| F[Final Grounded Comparison Report]
    V -->|needs_revision & revision_count < 2| A
    V -->|escalate_human_review| H[Human Review Escalation Panel]
```

### ASCII Workflow

```text
User Query
    |
    v
Retrieval Agent
    |
    v
Analysis Agent <-------------------+
    |                              |
    v                              |
Verification Agent                 |
    |                              |
    +------ Approved ----------> Final Report
    |                              |
    +------ Needs Revision --------+  (Max 2 automatic revisions)
    |
    +------ Human Review ------> Escalation Panel
```

- **Revision Loop:** When the Verification Agent detects unsupported claims, inaccurate values, or invalid page/section citations (`revision_count < 2`), it increments `revision_count`, writes specific corrections into `reviewer_feedback`, and routes back to the Analysis Agent.
- **Human-Review Escalation:** If requested metrics are missing from all uploaded PDFs, if empirical contradictions cannot be reconciled, or if unsupported claims persist after 2 automatic revisions, `needs_human_review` is set to `True` and automatic finalization halts with a structured `escalation_message`.

---

## 5. Sample Research Documents

Three open-access RAG papers from arXiv are included in `sample_papers/` for immediate evaluation:

| File | Paper Title | Pages | Chunks | Source URL |
| :--- | :--- | :---: | :---: | :--- |
| `sample_papers/lewis2020_rag.pdf` | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | 19 | 97 | https://arxiv.org/pdf/2005.11401.pdf |
| `sample_papers/gao2022_hyde.pdf` | Precise Zero-Shot Dense Retrieval without Relevance Labels | 11 | 59 | https://arxiv.org/pdf/2212.10496.pdf |
| `sample_papers/asai2023_selfrag.pdf` | SELF-RAG: LEARNING TO RETRIEVE, GENERATE, AND CRITIQUE THROUGH SELF-REFLECTION | 30 | 147 | https://arxiv.org/pdf/2310.11511.pdf |

---

## 6. Installation and Setup

Requires **Python 3.11 or 3.12**.

```bash
# 1. Clone the repository
git clone https://github.com/aadhi454/PaperCompare-MultiAgent.git
cd PaperCompare-MultiAgent

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

# 5. Run the Streamlit application
streamlit run app.py
```

Run automated tests:

```bash
.venv/bin/pytest -v
```

---

## 7. Configuration and Security

Default environment variables (`.env.example` and `.streamlit/secrets.toml.example`):

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
CHROMA_DIR=./chroma_db
```

- **Priority Order:** Session-only sidebar input -> `.streamlit/secrets.toml` -> `.env` / environment variables.
- **Security Hygiene:** `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, `.venv/`, `chroma_db/`, `__pycache__/`, and `.pytest_cache/`. Never commit real API keys or credential files to Git. Error messages automatically redact API keys if present.

---

## 8. Streamlit Cloud Deployment

**Live Deployment:** https://papercompare-multiagent.streamlit.app/

1. Push the repository to GitHub (`https://github.com/aadhi454/PaperCompare-MultiAgent`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select repository `aadhi454/PaperCompare-MultiAgent`, branch `main`, and main file `app.py`.
4. Open **App Settings -> Secrets** and paste the contents of `.streamlit/secrets.toml.example` with your real `GEMINI_API_KEY`.
5. Deploy the app.

> **Persistence Note:** Streamlit Community Cloud uses an ephemeral container filesystem; local `./chroma_db` storage resets whenever the app container restarts or redeploys. Users can re-index uploaded PDFs or click **Load 3 Sample RAG Papers** in one click.

---

## 9. Docker Deployment

```bash
# Build the Docker image
docker build -t papercompare-ai .

# Run the container (pass your API key at runtime; never bake .env into the image)
docker run --rm -p 8501:8501 \
  -e GEMINI_API_KEY="your_actual_gemini_api_key" \
  papercompare-ai
```

Then open `http://localhost:8501` in your browser.

---

## 10. Demonstration Evidence

Captured from executing `.venv/bin/python run_demo.py` against the three sample PDFs in `sample_papers/` using the live Google Gemini API (`gemini-3.5-flash-lite` + `models/gemini-embedding-001`) and ChromaDB (`./chroma_db`).

### Demonstration 1 — Cross-Paper Comparison (`demo_outputs/cross_paper_comparison.txt`)
- **Indexed Papers:** 3 PDFs (`lewis2020_rag.pdf`: 19 pages / 97 chunks; `gao2022_hyde.pdf`: 11 pages / 59 chunks; `asai2023_selfrag.pdf`: 30 pages / 147 chunks — 303 chunks total).
- **Balanced Retrieval:** `24` chunks retrieved across 4 sub-queries (`8` chunks per paper; max cosine similarities `0.8001` Self-RAG, `0.7887` HyDE, `0.7696` RAG; `0` missing/insufficient papers).
- **Multi-Agent Trace:**
  - Step 1: `Retrieval Agent` -> decomposed query into 4 sub-queries and executed balanced ChromaDB search -> routed to `Analysis Agent`.
  - Step 2: `Analysis Agent` -> generated 6 cited findings, 1 incomparability warning, and 3 comparison matrix rows -> routed to `Verification Agent`.
  - Step 3: `Verification Agent` -> audited 6 findings and 3 matrix rows against 24 retrieved passages -> `approved` (`verified_claims_count: 6`, `unsupported_claims: []`).
- **Captured Cited Findings (Excerpts):**
  - *"SELF-RAG trains an arbitrary LM in an end-to-end manner to learn to reflect on its own generation process by generating both task output and intermittent special reflection tokens."* `[SELF-RAG: LEARNING TO RETRIEVE, GENERATE, AND CRITIQUE THROUGH SELF-REFLECTION, Page 1, Section Introduction]`
  - *"Short-form generation tasks for SELF-RAG include two open-domain question answering datasets, PopQA (long-tail subset with 1,399 rare entity queries) and TriviaQA-unfiltered (11,313 test queries)."* `[SELF-RAG: LEARNING TO RETRIEVE, GENERATE, AND CRITIQUE THROUGH SELF-REFLECTION, Page 7, Section Experiments]`
  - *"HyDE utilizes an instruction-following language model to generate a hypothetical document, which is then encoded using an unsupervised contrastive encoder into an embedding vector to search against corpus embeddings without requiring relevance labels."* `[Precise Zero-Shot Dense Retrieval without Relevance Labels, Page 2, Section Introduction]`
  - *"RAG models leverage two main components: a retriever p_eta(z|x) based on DPR returning top-K truncated distributions over text passages, and a generator p_theta(yi|x, z, y1:i-1) initialized from a pre-trained seq2seq model (BART) fine-tuned end-to-end."* `[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, Page 2, Section Introduction]`
- **Incomparability Warning:** Flags that SELF-RAG, RAG, and HyDE evaluate disparate benchmarks (PopQA/TriviaQA-unfiltered vs. knowledge-intensive QA vs. web search/fact verification), use distinct backbones, and mix unsupervised zero-shot with fine-tuned training setups, making direct scalar ranking invalid.

### Demonstration 2 — Missing-Evidence Escalation (`demo_outputs/missing_evidence_escalation.txt`)
- **Query:** `Compare the exact inference latency in milliseconds on NVIDIA H100 GPUs and training CO2 emissions reported across these papers.`
- **Balanced Retrieval:** `23` chunks retrieved (`7` Self-RAG, `8` HyDE, `8` RAG).
- **Grounded Limitation Analysis:** Notes that none of the papers report H100 millisecond latency or CO2 emissions, citing only actual hardware mentioned in the sources (`Quadro RTX 6000 GPUs` in Self-RAG Page 19 Appendix and `32GB NVIDIA V100 GPUs` in RAG Page 17).
- **Outcome:** `status: "escalate_human_review"`, `needs_human_review: True`, `comparison_matrix: []`.
- **Missing Evidence Recorded:**
  - `"Exact inference latency in milliseconds on NVIDIA H100 GPUs"`
  - `"Training CO2 emissions"`
- **Escalation Message:** Automatic verification halted to prevent fabrication of unreported hardware or emissions measurements.
