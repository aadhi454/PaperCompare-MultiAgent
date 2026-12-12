"""Violet Cosmos dark UI/UX styling and HTML components for PaperCompare AI."""

from __future__ import annotations

import html
from typing import Any, Dict, List


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --cosmos-bg: #080012;
    --cosmos-card: rgba(18, 8, 36, 0.72);
    --cosmos-border: rgba(192, 132, 252, 0.24);
    --violet-neon: #c084fc;
    --violet-primary: #7c3aed;
    --indigo-accent: #6366f1;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
}

.stApp {
    background-color: #080012 !important;
    background-image:
        radial-gradient(ellipse at 12% 0%, rgba(124, 58, 237, 0.24) 0px, transparent 52%),
        radial-gradient(ellipse at 88% 8%, rgba(192, 132, 252, 0.14) 0px, transparent 48%),
        radial-gradient(ellipse at 50% 100%, rgba(99, 102, 241, 0.12) 0px, transparent 55%) !important;
    background-attachment: fixed !important;
    font-family: 'Inter', sans-serif;
}

/* Glassmorphism containers for bordered Streamlit containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(155deg, rgba(22, 10, 44, 0.78), rgba(11, 5, 24, 0.85)) !important;
    border: 1px solid rgba(192, 132, 252, 0.24) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px rgba(8, 0, 18, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(14px) !important;
    padding: 0.35rem 0.45rem !important;
}

/* Distinct styling for secondary buttons (demo pills, Clear Collection, Sample Loader) */
button[kind="secondary"],
div[data-testid="stButton"] > button[kind="secondary"] {
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.18), rgba(76, 29, 149, 0.26)) !important;
    border: 1px solid rgba(192, 132, 252, 0.38) !important;
    color: #ede9fe !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 2.55rem !important;
    line-height: 1.25 !important;
    padding: 0.45rem 0.75rem !important;
    transition: all 0.18s ease !important;
}

button[kind="secondary"] p,
div[data-testid="stButton"] > button[kind="secondary"] p {
    white-space: normal !important;
    line-height: 1.25 !important;
}

button[kind="secondary"]:hover,
div[data-testid="stButton"] > button[kind="secondary"]:hover {
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.34), rgba(109, 40, 217, 0.42)) !important;
    border-color: #c084fc !important;
    box-shadow: 0 0 16px rgba(192, 132, 252, 0.28) !important;
    color: #ffffff !important;
}

/* Primary action buttons */
button[kind="primary"],
div[data-testid="stButton"] > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #7c3aed, #6366f1) !important;
    border: 1px solid rgba(192, 132, 252, 0.55) !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 18px rgba(124, 58, 237, 0.38) !important;
}

button[kind="primary"]:hover,
div[data-testid="stButton"] > button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
    box-shadow: 0 6px 24px rgba(192, 132, 252, 0.48) !important;
    border-color: #e9d5ff !important;
}

.vc-hero {
    margin: 0.15rem 0 1.25rem;
    padding: 1.45rem 1.7rem;
    border-radius: 18px;
    background: linear-gradient(140deg, rgba(18, 6, 36, 0.94) 0%, rgba(8, 0, 18, 0.96) 100%);
    border: 1px solid rgba(192, 132, 252, 0.48);
    box-shadow: 0 0 28px rgba(124, 58, 237, 0.25), inset 0 1px 0 rgba(192, 132, 252, 0.2);
    backdrop-filter: blur(18px);
}

.vc-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.28rem 0.72rem;
    border-radius: 9999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    background: rgba(124, 58, 237, 0.2);
    color: #e9d5ff;
    border: 1px solid rgba(192, 132, 252, 0.42);
}

.vc-badge-green {
    background: rgba(16, 185, 129, 0.14);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35);
}

.vc-badge-amber {
    background: rgba(245, 158, 11, 0.14);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.38);
}

.vc-badge-rose {
    background: rgba(244, 63, 94, 0.16);
    color: #fda4af;
    border: 1px solid rgba(244, 63, 94, 0.45);
}

.vc-pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10b981;
    display: inline-block;
    box-shadow: 0 0 8px #10b981;
    animation: vc-pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}

@keyframes vc-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.9); }
}

.vc-paper-pill {
    display: flex;
    flex-direction: column;
    gap: 0.22rem;
    padding: 0.68rem 0.85rem;
    border-radius: 11px;
    background: rgba(124, 58, 237, 0.13);
    border: 1px solid rgba(192, 132, 252, 0.3);
    margin-bottom: 0.55rem;
}

.vc-citation-pill {
    display: inline-flex;
    align-items: center;
    background: rgba(124, 58, 237, 0.22);
    color: #e9d5ff;
    border: 1px solid rgba(192, 132, 252, 0.45);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.2rem 0.58rem;
    border-radius: 7px;
    margin-top: 0.45rem;
}

.pc-card {
    padding: 1rem 1.15rem;
    border-radius: 12px;
    background: rgba(18, 8, 36, 0.78);
    border: 1px solid rgba(192, 132, 252, 0.22);
    margin-bottom: 0.75rem;
}

.pc-warning-card {
    padding: 1rem 1.15rem;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.1), rgba(124, 58, 237, 0.08));
    border: 1px solid rgba(245, 158, 11, 0.42);
    margin-bottom: 0.75rem;
}

.pc-escalation-card {
    padding: 1.25rem 1.35rem;
    border-radius: 14px;
    background: linear-gradient(145deg, rgba(136, 19, 55, 0.28), rgba(24, 6, 32, 0.92));
    border: 2px solid rgba(251, 113, 133, 0.72);
    box-shadow: 0 0 24px rgba(244, 63, 94, 0.22);
    margin-bottom: 1rem;
}

.vc-stepper {
    display: flex;
    align-items: stretch;
    justify-content: space-between;
    gap: 0.65rem;
    flex-wrap: wrap;
    margin: 0.4rem 0 1rem;
}

.vc-step-node {
    flex: 1 1 210px;
    padding: 0.85rem 1rem;
    border-radius: 12px;
    background: rgba(18, 8, 36, 0.82);
    border: 1px solid rgba(192, 132, 252, 0.28);
}

.vc-step-arrow {
    display: flex;
    align-items: center;
    justify-content: center;
    color: #c084fc;
    font-size: 1.2rem;
    font-weight: 800;
}
</style>
"""


def get_hero_header_html(active_model: str = "gemini-3.5-flash-lite") -> str:
    """Render the Violet Cosmos Hero Header with neon-violet glow border and live badges."""
    model_label = active_model.strip() if active_model else "gemini-3.5-flash-lite"
    if model_label == "gemini-3.5-flash-lite":
        model_display = "Gemini 3.5 Flash-Lite"
    else:
        model_display = model_label
    safe_model = html.escape(model_display)

    return f"""
    <div class="vc-hero">
      <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:1rem;">
        <div style="display:flex; align-items:center; gap:0.95rem;">
          <div style="width:46px; height:46px; border-radius:12px;
          background:linear-gradient(135deg, #7c3aed, #c084fc);
          display:flex; align-items:center; justify-content:center; font-size:1.35rem;
          box-shadow:0 0 22px rgba(192, 132, 252, 0.45);">
            🔬
          </div>
          <div>
            <div style="font-size:1.5rem; font-weight:800; color:#f8fafc; letter-spacing:-0.025em; line-height:1.15;">
              PaperCompare AI
            </div>
            <div style="font-size:0.86rem; color:#d8b4fe; font-weight:500; margin-top:0.2rem;">
              Multi-Agent Research Paper Comparison &amp; Verification Engine
            </div>
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:0.55rem; flex-wrap:wrap;">
          <span class="vc-badge vc-badge-green">
            <span class="vc-pulse-dot"></span> 3 Agents Active
          </span>
          <span class="vc-badge">{safe_model}</span>
          <span class="vc-badge">ChromaDB RAG</span>
        </div>
      </div>
    </div>
    """


def get_paper_pills_html(inventory: List[Dict[str, Any]]) -> str:
    """Render status pills for every indexed paper in the Document Hub."""
    cards: List[str] = []
    for paper in inventory:
        title = html.escape(str(paper.get("paper_title") or paper.get("doc_id") or "Untitled"))
        doc_id = html.escape(str(paper.get("doc_id") or ""))
        pages = int(paper.get("page_count") or 0)
        chunks = int(paper.get("chunk_count") or 0)
        cards.append(
            f"""
            <div class="vc-paper-pill">
              <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.5rem;">
                <span style="font-size:0.86rem; font-weight:700; color:#f8fafc; line-height:1.3;">{title}</span>
                <span class="vc-badge vc-badge-green" style="font-size:0.68rem; padding:0.15rem 0.5rem; white-space:nowrap;">
                  {pages}p · {chunks} chunks
                </span>
              </div>
              <div style="font-size:0.74rem; color:#c4b5fd; font-family:'JetBrains Mono', monospace;">
                {doc_id}
              </div>
            </div>
            """
        )
    return "\n".join(cards)


def get_pipeline_stepper_html(result: Dict[str, Any]) -> str:
    """Render horizontal 3-stage LangGraph pipeline progress stepper with status pills."""
    trace = result.get("agent_trace") or []
    agents_ran = {step.get("agent") for step in trace}
    revision_count = int(result.get("revision_count") or 0)
    v_report = result.get("verification_report") or {}
    v_status = str(v_report.get("status") or "approved")
    needs_hr = bool(result.get("needs_human_review"))

    # Stage 1 pill
    s1_pill = '<span class="vc-badge vc-badge-green">Completed</span>' if "Retrieval Agent" in agents_ran else '<span class="vc-badge">Pending</span>'
    s1_meta = f"{len(result.get('sub_queries') or [])} sub-queries · {len(result.get('retrieved_evidence') or [])} chunks"

    # Stage 2 pill
    if "Analysis Agent" not in agents_ran:
        s2_pill = '<span class="vc-badge">Pending</span>'
    elif revision_count > 0:
        s2_pill = f'<span class="vc-badge vc-badge-amber">Revision Loop ({revision_count}x)</span>'
    else:
        s2_pill = '<span class="vc-badge vc-badge-green">Completed</span>'
    draft = result.get("draft_analysis") or {}
    s2_meta = f"{len(draft.get('published_findings') or [])} findings · {len(draft.get('comparison_matrix') or [])} matrix rows"

    # Stage 3 pill
    if "Verification Agent" not in agents_ran:
        s3_pill = '<span class="vc-badge">Pending</span>'
    elif needs_hr or v_status == "escalate_human_review":
        s3_pill = '<span class="vc-badge vc-badge-rose">Escalated to Human Review</span>'
    elif v_status == "needs_revision":
        s3_pill = '<span class="vc-badge vc-badge-amber">Revision Loop</span>'
    else:
        s3_pill = '<span class="vc-badge vc-badge-green">Completed · Approved</span>'
    s3_meta = f"Verified claims: {int(v_report.get('verified_claims_count') or 0)}"

    return f"""
    <div class="vc-stepper">
      <div class="vc-step-node">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem; margin-bottom:0.35rem;">
          <span style="font-weight:700; color:#f8fafc; font-size:0.9rem;">1. Retrieval Agent</span>
          {s1_pill}
        </div>
        <div style="font-size:0.77rem; color:#cbd5e1;">{html.escape(s1_meta)}</div>
      </div>
      <div class="vc-step-arrow">→</div>
      <div class="vc-step-node">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem; margin-bottom:0.35rem;">
          <span style="font-weight:700; color:#f8fafc; font-size:0.9rem;">2. Analysis Agent</span>
          {s2_pill}
        </div>
        <div style="font-size:0.77rem; color:#cbd5e1;">{html.escape(s2_meta)}</div>
      </div>
      <div class="vc-step-arrow">→</div>
      <div class="vc-step-node">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem; margin-bottom:0.35rem;">
          <span style="font-weight:700; color:#f8fafc; font-size:0.9rem;">3. Verification Agent</span>
          {s3_pill}
        </div>
        <div style="font-size:0.77rem; color:#cbd5e1;">{html.escape(s3_meta)}</div>
      </div>
    </div>
    """
