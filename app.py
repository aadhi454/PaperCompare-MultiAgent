"""PaperCompare AI — Multi-Agent Research Paper Comparison Assistant."""

from __future__ import annotations

import html
import os
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from researchmate.agents.graph import run_comparison_pipeline
from researchmate.config import MODEL_FALLBACKS, settings
from researchmate.pdf import PDFProcessingError
from researchmate.rag import (
    EmbeddingError,
    MissingAPIKeyError,
    RAGError,
    clear_collection,
    format_actionable_error,
    get_collection_inventory,
    index_papers,
    verify_api_key,
)
from researchmate.styles import (
    CUSTOM_CSS,
    get_hero_header_html,
    get_paper_pills_html,
    get_pipeline_stepper_html,
)

SAMPLE_PAPER_PATHS = [
    os.path.join("sample_papers", "lewis2020_rag.pdf"),
    os.path.join("sample_papers", "gao2022_hyde.pdf"),
    os.path.join("sample_papers", "asai2023_selfrag.pdf"),
]

DEMO_QUERIES = {
    "Demo 1: Grounded Comparison": (
        "Compare the retrieval mechanisms, training strategies, datasets, and reported QA benchmark "
        "results across all indexed papers."
    ),
    "Demo 2: Incomparability Check": (
        "Directly rank which paper achieves the highest overall accuracy across all benchmarks "
        "and explain if any reported metrics cannot be directly compared."
    ),
    "Demo 3: Missing-Evidence Escalation": (
        "Compare the exact inference latency in milliseconds on NVIDIA H100 GPUs and training CO2 "
        "emissions reported across these papers."
    ),
}

MATRIX_COLUMNS = [
    "Method",
    "Dataset/Benchmark",
    "Key Metric",
    "Reported Score",
    "Citation",
]


st.set_page_config(
    page_title="PaperCompare AI · Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(CUSTOM_CSS)


def _init_session_state() -> None:
    defaults = {
        "comparison_result": None,
        "last_query": "",
        "query_input": "",
        "human_reviews": {},
        "last_index_message": None,
        "last_error_message": None,
        "last_query_error": None,
        "api_verify_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _has_valid_api_key() -> bool:
    key = settings.gemini_api_key
    return bool(
        key
        and key.strip()
        not in ("", "your_api_key_here", "your_gemini_api_key_here", "replace-with-your-gemini-api-key")
    )


def _run_indexing(files_payload: List[Any], source_label: str) -> None:
    st.session_state["last_error_message"] = None
    st.session_state["last_query_error"] = None
    st.session_state["last_index_message"] = None

    with st.status(f"Indexing {source_label}...", expanded=True) as status_box:
        def on_progress(stage: str, message: str, elapsed: float) -> None:
            status_box.write(f"[{elapsed:.1f}s] {message}")

        try:
            summary = index_papers(files_payload, progress_callback=on_progress)
            indexed = len([p for p in summary["papers"] if p["status"] == "indexed"])
            already = len([p for p in summary["papers"] if p["status"] == "Already indexed"])
            total_chunks = summary["total_chunks_added"]
            status_box.update(
                label=f"Processed {len(summary['papers'])} papers ({total_chunks} new chunks, {already} already indexed)",
                state="complete",
                expanded=False,
            )
            st.session_state["last_index_message"] = (
                f"Processed {len(summary['papers'])} paper(s): "
                f"{indexed} newly indexed ({total_chunks} chunks embedded), {already} Already indexed."
            )
        except (PDFProcessingError, MissingAPIKeyError, EmbeddingError, RAGError) as exc:
            err_msg = format_actionable_error(exc)
            status_box.update(label="Indexing failed", state="error", expanded=True)
            status_box.error(err_msg)
            st.session_state["last_error_message"] = err_msg
        except Exception as exc:
            err_msg = format_actionable_error(exc)
            status_box.update(label="Indexing failed", state="error", expanded=True)
            status_box.error(err_msg)
            st.session_state["last_error_message"] = err_msg


def _execute_comparison(query_text: str) -> None:
    st.session_state["last_error_message"] = None
    st.session_state["last_query_error"] = None
    st.session_state["last_index_message"] = None

    clean_query = (query_text or "").strip()
    if not clean_query:
        st.session_state["last_query_error"] = "Please enter a research comparison query first."
        return

    if not _has_valid_api_key():
        st.session_state["last_query_error"] = (
            "Gemini API key is required. Configure GEMINI_API_KEY in .env / Streamlit Secrets, "
            "or enter a key under 'Session API Key' in the sidebar."
        )
        return

    inventory = get_collection_inventory().get("indexed_papers", [])
    if not inventory:
        st.session_state["last_query_error"] = (
            "No papers are indexed in ChromaDB yet. Upload PDFs or click "
            "'Load 3 Sample RAG Papers' in the Document Hub above."
        )
        return

    st.session_state["last_query"] = clean_query

    with st.status("Running 3-Agent LangGraph Comparison Pipeline...", expanded=True) as run_status:
        run_status.write("1. Retrieval Agent decomposing query and querying ChromaDB per paper (top_k=3, max 12 chunks)...")
        run_status.write("2. Analysis Agent synthesizing evidence-grounded comparison...")
        run_status.write("3. Verification Agent auditing claims, citations, and evidence completeness...")
        try:
            result = run_comparison_pipeline(
                user_query=clean_query,
                indexed_papers=inventory,
                top_k_per_paper=3,
                max_total_chunks=12,
            )
            st.session_state["comparison_result"] = result
            v_status = (result.get("verification_report") or {}).get("status", "unknown")
            revisions = int(result.get("revision_count") or 0)
            run_status.update(
                label=f"Pipeline finished · Status: {v_status} · Revisions: {revisions}",
                state="complete" if v_status == "approved" else "error" if result.get("needs_human_review") else "complete",
                expanded=False,
            )
        except Exception as exc:
            err_msg = format_actionable_error(exc)
            run_status.update(label="Multi-agent pipeline failed", state="error", expanded=True)
            run_status.error(err_msg)
            st.session_state["last_query_error"] = err_msg


def _render_sidebar() -> None:
    """Lightweight sidebar: architecture, active model badges, session key override, and developer info."""
    with st.sidebar:
        st.markdown("### 🌌 System Architecture")
        st.html(
            """
            <div class="pc-card" style="padding:0.8rem 0.9rem; margin-bottom:0.65rem;">
              <div style="font-size:0.78rem; font-weight:700; color:#e9d5ff; margin-bottom:0.35rem;">
                LangGraph 3-Agent Pipeline
              </div>
              <div style="font-size:0.76rem; color:#cbd5e1; line-height:1.5;">
                1. <strong>Retrieval Agent</strong> · Balanced per-paper RAG<br/>
                2. <strong>Analysis Agent</strong> · Findings vs. synthesis<br/>
                3. <strong>Verification Agent</strong> · Audit, revision loop &amp; escalation
              </div>
            </div>
            """
        )

        st.markdown("### ⚡ Active Gemini Stack")
        model_choices = list(MODEL_FALLBACKS)
        current_model = settings.gemini_model
        if current_model not in model_choices:
            model_choices.insert(0, current_model)

        st.html(
            f"""
            <div style="display:flex; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.65rem;">
              <span class="vc-badge">{html.escape(current_model)}</span>
              <span class="vc-badge">{html.escape(settings.gemini_embedding_model)}</span>
              <span class="vc-badge {'vc-badge-green' if _has_valid_api_key() else 'vc-badge-amber'}">
                {'API Key Ready' if _has_valid_api_key() else 'API Key Needed'}
              </span>
            </div>
            """
        )

        selected_model = st.selectbox(
            "Model Override",
            options=model_choices,
            index=model_choices.index(current_model),
            key="sidebar_model_select",
        )
        if selected_model != st.session_state.get("user_gemini_model"):
            st.session_state["user_gemini_model"] = selected_model

        with st.expander("🔑 Session API Key", expanded=not _has_valid_api_key()):
            entered_key = st.text_input(
                "Gemini API Key (Session Only)",
                type="password",
                value=st.session_state.get("user_gemini_api_key", ""),
                placeholder="Enter key for this session...",
                help="Overrides .env / Secrets immediately for this browser session; never written to disk.",
                key="sidebar_api_key_input",
            )
            clean_entered = (entered_key or "").strip()
            if clean_entered:
                st.session_state["user_gemini_api_key"] = clean_entered
            elif "user_gemini_api_key" in st.session_state and entered_key == "":
                st.session_state["user_gemini_api_key"] = ""

            if st.button("Verify Key", type="secondary", use_container_width=True, key="sidebar_verify_key_btn"):
                with st.spinner("Testing Gemini LLM & Embedding endpoints..."):
                    st.session_state["api_verify_result"] = verify_api_key(
                        api_key=settings.gemini_api_key,
                        llm_model=settings.gemini_model,
                        embedding_model=settings.gemini_embedding_model,
                    )

            verify_res = st.session_state.get("api_verify_result")
            if verify_res:
                llm_badge_cls = "vc-badge-green" if verify_res["llm_ok"] else "vc-badge-rose"
                emb_badge_cls = "vc-badge-green" if verify_res["embedding_ok"] else "vc-badge-rose"
                st.html(
                    f"""
                    <div style="display:flex; flex-direction:column; gap:0.35rem; margin-top:0.35rem;">
                      <span class="vc-badge {llm_badge_cls}">
                        {'✅' if verify_res['llm_ok'] else '❌'} LLM: {html.escape(verify_res['llm_model'])}
                      </span>
                      <span class="vc-badge {emb_badge_cls}">
                        {'✅' if verify_res['embedding_ok'] else '❌'} Embeddings: {html.escape(verify_res['embedding_model'])}
                      </span>
                    </div>
                    """
                )
                if not verify_res["llm_ok"]:
                    st.caption(verify_res["llm_detail"])
                if not verify_res["embedding_ok"]:
                    st.caption(verify_res["embedding_detail"])

        st.divider()
        st.markdown("### 👨‍💻 Developer Details")
        st.html(
            """
            <div class="pc-card" style="padding:0.8rem 0.9rem;">
              <div style="font-size:0.85rem; font-weight:700; color:#f8fafc;">
                Salagundi Adikeshava Reddy
              </div>
              <div style="font-size:0.76rem; color:#d8b4fe; font-family:'JetBrains Mono', monospace; margin-top:0.2rem;">
                Roll No: 1CR24AD106
              </div>
              <div style="font-size:0.76rem; color:#cbd5e1; margin-top:0.15rem;">
                GitHub: <strong>aadhi454</strong>
              </div>
            </div>
            """
        )


def _render_document_hub() -> None:
    """Main-screen glassmorphism Document Upload & Collection Hub."""
    with st.container(border=True):
        st.markdown("#### 📂 Document Upload & Collection Hub")
        st.caption("Upload multiple research PDFs or load the 3 sample RAG papers directly from the main workspace.")

        left_col, right_col = st.columns([1.05, 1.15], gap="large")

        with left_col:
            st.markdown("**Upload Research PDFs**")
            uploaded_files = st.file_uploader(
                "Drag & drop PDFs here",
                type=["pdf"],
                accept_multiple_files=True,
                help="Select two or more academic PDFs to extract, chunk, and index into ChromaDB.",
                key="main_multi_pdf_uploader",
            )
            if uploaded_files:
                st.caption(f"{len(uploaded_files)} file(s) staged for indexing")
            if st.button(
                "Index Uploaded PDFs",
                type="primary",
                use_container_width=True,
                disabled=not uploaded_files,
            ):
                _run_indexing(uploaded_files, f"{len(uploaded_files)} uploaded PDF(s)")

        with right_col:
            inventory = get_collection_inventory().get("indexed_papers", [])
            st.markdown(f"**Active Collection ({len(inventory)} indexed)**")

            if inventory:
                st.html(get_paper_pills_html(inventory))
            else:
                st.info("No papers indexed yet. Upload PDFs on the left or load the 3 sample papers below.")

            btn_col1, btn_col2 = st.columns(2)
            samples_exist = all(os.path.exists(p) for p in SAMPLE_PAPER_PATHS)
            with btn_col1:
                if st.button(
                    "Load 3 Sample RAG Papers",
                    type="secondary",
                    use_container_width=True,
                    disabled=not samples_exist,
                ):
                    _run_indexing(SAMPLE_PAPER_PATHS, "3 sample RAG papers")
            with btn_col2:
                if st.button(
                    "Clear Collection",
                    type="secondary",
                    use_container_width=True,
                    disabled=not inventory,
                ):
                    clear_collection()
                    st.session_state["comparison_result"] = None
                    st.session_state["last_index_message"] = "Cleared all papers from ChromaDB collection."
                    st.rerun()

        if st.session_state.get("last_index_message"):
            st.success(st.session_state["last_index_message"])
        if st.session_state.get("last_error_message"):
            st.error(st.session_state["last_error_message"])


def _render_query_and_demo_card() -> None:
    """Glassmorphism Query & Demo Control Card."""
    with st.container(border=True):
        st.markdown("#### 🎯 Cross-Paper Comparison Query & One-Click Demos")
        demo_cols = st.columns(3, gap="medium")
        for idx, (label, prompt_text) in enumerate(DEMO_QUERIES.items()):
            with demo_cols[idx]:
                if st.button(label, type="secondary", use_container_width=True, help=prompt_text):
                    st.session_state["query_input"] = prompt_text
                    _execute_comparison(prompt_text)

        with st.form("comparison_query_form", border=False):
            query_val = st.text_area(
                "Cross-Paper Comparison Query",
                value=st.session_state.get("query_input", ""),
                placeholder="Ask a multi-paper comparison question (e.g., Compare architectures, datasets, reported metrics, and limitations across all indexed papers)...",
                height=88,
            )
            run_clicked = st.form_submit_button("Run Multi-Agent Comparison", type="primary", use_container_width=True)
            if run_clicked:
                st.session_state["query_input"] = query_val
                _execute_comparison(query_val)

        if st.session_state.get("last_query_error"):
            st.error(st.session_state["last_query_error"])


def _render_human_review_card(result: Dict[str, Any]) -> None:
    if not result.get("needs_human_review"):
        return

    report = result.get("verification_report") or {}
    missing_ev = report.get("missing_evidence") or []
    contradictions = report.get("contradictions_found") or []
    reviewer_feedback = report.get("reviewer_feedback") or ""
    escalation_message = result.get("escalation_message") or report.get("escalation_reason") or ""

    st.markdown("#### 🚨 Human Review Escalation Required")
    st.html(
        f"""
        <div class="pc-escalation-card">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.55rem;">
            <span style="font-weight:800; color:#fda4af; font-size:1.02rem;">
              Automatic Verification Halted — Human Sign-Off Required
            </span>
            <span class="vc-badge vc-badge-rose">Status: {html.escape(str(report.get('status', 'escalate_human_review')))}</span>
          </div>
          <div style="color:#f8fafc; font-size:0.9rem; line-height:1.55; margin-bottom:0.55rem;">
            {html.escape(escalation_message)}
          </div>
          <div style="color:#e2e8f0; font-size:0.83rem; line-height:1.45;">
            <strong>Limitation Statement:</strong> PaperCompare AI refuses to fabricate unmeasured numbers,
            missing hardware benchmarks, or artificial consensus across conflicting evidence.
          </div>
        </div>
        """
    )

    col_miss, col_conf = st.columns(2, gap="medium")
    with col_miss:
        st.markdown("**Missing Evidence Summary**")
        if missing_ev:
            for item in missing_ev:
                st.warning(item)
        else:
            st.caption("No missing evidence entries recorded.")
    with col_conf:
        st.markdown("**Contradictions & Auditor Notes**")
        if contradictions:
            for item in contradictions:
                st.error(item)
        if reviewer_feedback:
            st.info(reviewer_feedback)

    query_key = result.get("user_query") or st.session_state.get("last_query") or "default"
    saved_reviews = st.session_state.get("human_reviews", {})
    existing_review = saved_reviews.get(query_key, {})

    with st.container(border=True):
        st.markdown("**Human Reviewer Decision / Note (Inline Sign-Off)**")
        with st.form(key=f"human_review_form_{abs(hash(query_key))}", border=False):
            decision_options = [
                "Requires Further Review",
                "Rejected — Insufficient Evidence",
                "Human Approved with Caveats",
            ]
            default_idx = (
                decision_options.index(existing_review["decision"])
                if existing_review.get("decision") in decision_options
                else 0
            )
            c1, c2 = st.columns([1, 2])
            with c1:
                decision = st.selectbox("Reviewer Decision", options=decision_options, index=default_idx)
            with c2:
                note = st.text_input(
                    "Human Reviewer Decision / Note",
                    value=existing_review.get("note", ""),
                    placeholder="Record verification caveats, source page checks, or sign-off notes...",
                )
            if st.form_submit_button("Save Reviewer Sign-Off", type="primary"):
                st.session_state["human_reviews"][query_key] = {
                    "decision": decision,
                    "note": note.strip(),
                }
                st.success(
                    f"Saved sign-off: '{decision}' (automated verification status remains '{report.get('status')}')."
                )

    if query_key in st.session_state.get("human_reviews", {}):
        rec = st.session_state["human_reviews"][query_key]
        st.caption(f"Recorded Reviewer Sign-Off: **{rec['decision']}** | Note: {rec['note'] or 'None'}")


def _render_tabbed_output(result: Dict[str, Any]) -> None:
    draft = result.get("draft_analysis") or {}
    findings = draft.get("published_findings") or []
    interpretation = draft.get("analytical_interpretation") or ""
    incomparable = draft.get("incomparable_results") or []
    matrix = draft.get("comparison_matrix") or []
    unreported = draft.get("unreported_aspects") or []
    evidence = result.get("retrieved_evidence") or []
    trace = result.get("agent_trace") or []
    report = result.get("verification_report") or {}

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Comparison Matrix & Published Findings",
            "🧠 Analytical Interpretation & Incomparability Warnings",
            "🤖 Agent Trace & Verification Audit",
        ]
    )

    with tab1:
        st.markdown("#### Cross-Paper Comparison Matrix")
        if matrix:
            df = pd.DataFrame(matrix)
            for col in MATRIX_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[MATRIX_COLUMNS]
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No comparable quantitative matrix rows were generated from the retrieved evidence.")

        st.markdown("#### Published Findings (Evidence-Grounded)")
        if not findings:
            st.info("No directly supported empirical findings were extracted for this query.")
        else:
            for f in findings:
                claim_text = html.escape(str(f.get("claim", "")))
                paper_title = html.escape(str(f.get("paper_title") or f.get("doc_id") or "Unknown Paper"))
                page_num = int(f.get("page") or 1)
                section_name = html.escape(str(f.get("section") or "General"))
                badge = f"[{paper_title} | Page {page_num} | Section {section_name}]"
                st.html(
                    f"""
                    <div class="pc-card">
                      <div style="color:#f8fafc; font-size:0.93rem; line-height:1.55;">{claim_text}</div>
                      <div class="vc-citation-pill">{badge}</div>
                    </div>
                    """
                )

        if unreported:
            st.warning("Unreported in Indexed Papers: " + " | ".join(unreported))

    with tab2:
        st.markdown("#### Analytical Interpretation (Cross-Paper Synthesis)")
        if interpretation:
            st.html(
                f"""
                <div class="pc-card" style="border-color: rgba(192, 132, 252, 0.42);">
                  <div style="font-size:0.75rem; font-weight:700; color:#d8b4fe; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.45rem;">
                    Synthesis · Separated from Published Findings
                  </div>
                  <div style="color:#f1f5f9; font-size:0.93rem; line-height:1.65; white-space:pre-wrap;">{html.escape(interpretation)}</div>
                </div>
                """
            )
        else:
            st.info("No cross-paper analytical interpretation available.")

        st.markdown("#### Incomparable Results & Methodological Warnings")
        if not incomparable:
            st.caption("No methodological incompatibilities flagged for the retrieved comparisons.")
        else:
            for inc in incomparable:
                papers_inv = html.escape(str(inc.get("papers_involved", "")))
                dims = html.escape(str(inc.get("differing_dimensions", "")))
                reason = html.escape(str(inc.get("reason", "")))
                limitation = html.escape(str(inc.get("limitation", "")))
                st.html(
                    f"""
                    <div class="pc-warning-card">
                      <div style="font-weight:750; color:#fbbf24; font-size:0.94rem; margin-bottom:0.35rem;">
                        ⚠️ Cannot Directly Compare: {papers_inv}
                      </div>
                      <div style="color:#fde68a; font-size:0.83rem; margin-bottom:0.35rem;">
                        <strong>Differing Dimensions:</strong> {dims}
                      </div>
                      <div style="color:#f8fafc; font-size:0.89rem; line-height:1.5; margin-bottom:0.25rem;">
                        <strong>Why Qualified / Invalid:</strong> {reason}
                      </div>
                      <div style="color:#cbd5e1; font-size:0.84rem; line-height:1.45;">
                        <strong>Limitation:</strong> {limitation}
                      </div>
                    </div>
                    """
                )

    with tab3:
        st.markdown("#### Verification Audit Summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Verification Status", str(report.get("status", "unknown")))
        c2.metric("Verified Claims", int(report.get("verified_claims_count") or 0))
        c3.metric("Revision Passes", int(result.get("revision_count") or 0))

        if report.get("reviewer_feedback"):
            st.info(f"Verification Auditor Feedback: {report['reviewer_feedback']}")

        st.markdown("#### Step-by-Step LangGraph Agent Trace")
        for entry in trace:
            agent_name = entry.get("agent", "Agent")
            role = entry.get("role", "")
            step_num = entry.get("step", "")
            routing = entry.get("routing_decision", "")
            v_res = entry.get("verification_result", "N/A")
            with st.expander(
                f"Step {step_num} · {agent_name} ({role}) — {routing}",
                expanded=(agent_name == "Verification Agent"),
            ):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Inputs Received**")
                    st.json(entry.get("inputs", {}))
                    st.markdown("**Work Performed**")
                    st.write(entry.get("work_performed", ""))
                with col_b:
                    st.markdown("**Outputs Generated**")
                    st.json(entry.get("outputs", {}))
                    st.markdown(f"**Verification Result:** `{v_res}`")
                    st.markdown(f"**Routing Decision:** `{routing}`")

        if evidence:
            with st.expander(f"📚 Raw Retrieved Evidence ({len(evidence)} balanced chunks)", expanded=False):
                for idx, ev in enumerate(evidence, start=1):
                    st.markdown(f"**{idx}. `{ev.get('citation', '')}`** (similarity: `{ev.get('score', 0.0):.3f}`)")
                    st.caption(ev.get("text", ""))
                    if idx < len(evidence):
                        st.divider()


def main() -> None:
    _init_session_state()
    _render_sidebar()

    st.html(get_hero_header_html(settings.gemini_model))
    _render_document_hub()
    _render_query_and_demo_card()

    result = st.session_state.get("comparison_result")
    if result:
        st.markdown("### ⚡ Multi-Agent Pipeline Execution")
        st.html(get_pipeline_stepper_html(result))
        _render_human_review_card(result)
        _render_tabbed_output(result)


if __name__ == "__main__":
    main()
