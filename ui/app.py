"""
Local GraphRAG — Precision Engineering Studio UI
Air-Gapped Academic Retrieval & Knowledge Graph Workbench:
- Dual-Workspace Navigation (Query Studio, Knowledge Graph Explorer, Document Ingestion)
- Interactive Force-Directed Knowledge Graph Visualizer (HTML5 Canvas)
- Dual-Retrieval Agent Reasoning Telemetry (ChromaDB + NetworkX Graph)
- Document Ingestion Pipeline (PDF / DOCX Extraction, Chunking, Embedding, Triple Generation)
- Air-Gapped Authentication & Multi-Conversation Session Management
"""

import os
import sys
import json
import html
import time
from datetime import datetime, timedelta
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import requests

# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import GRAPH_PATH as GRAPH_FILE_PATH

# ─── Configuration ────────────────────────────────────────────────────────────

API_BASE = os.getenv("GRAPHRAG_API_BASE", "http://127.0.0.1:8000").rstrip("/")
API_QUERY = f"{API_BASE}/api/query"
API_HEALTH = f"{API_BASE}/api/health"
API_AUTH_SIGNUP = f"{API_BASE}/api/auth/signup"
API_AUTH_SIGNIN = f"{API_BASE}/api/auth/signin"
API_AUTH_ME = f"{API_BASE}/api/auth/me"
API_AUTH_LOGOUT = f"{API_BASE}/api/auth/logout"
API_CONVERSATIONS = f"{API_BASE}/api/conversations"
API_UPLOAD = f"{API_BASE}/api/upload"
API_UPLOAD_STATUS = f"{API_BASE}/api/upload-status"
API_SUGGESTED_INQUIRIES = f"{API_BASE}/api/suggested-inquiries"

# ─── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="Local-Agentic-GraphRAG Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Design System & Styling (Complementing .streamlit/config.toml) ───────────

st.html("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

<style>
    :root {
        --bg-base: #0b0e14;
        --bg-surface: #121721;
        --bg-elevated: #1a2232;
        --bg-input: #151c29;
        
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        
        --border-subtle: rgba(255, 255, 255, 0.08);
        --border-medium: #1e293b;
        --border-focus: #38bdf8;
        
        --accent-vector: #38bdf8;
        --accent-vector-bg: rgba(56, 189, 248, 0.08);
        --accent-vector-border: rgba(56, 189, 248, 0.25);
        
        --accent-graph: #10b981;
        --accent-graph-bg: rgba(16, 185, 129, 0.08);
        --accent-graph-border: rgba(16, 185, 129, 0.25);
        
        --accent-router: #f59e0b;
        --accent-alert: #f43f5e;
        
        --font-heading: 'Plus Jakarta Sans', system-ui, sans-serif;
        --font-mono: 'JetBrains Mono', Consolas, monospace;
        
        --radius-sm: 4px;
        --radius-md: 6px;
        --radius-lg: 10px;
    }

    /* Headings & font polish */
    h1, h2, h3, h4, h5 {
        font-family: var(--font-heading);
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    code, pre, .mono-data {
        font-family: var(--font-mono) !important;
    }

    /* ─── Top Application Shell Bar ────────────────────────────────────── */
    .app-shell-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.75rem 1.25rem;
        background: var(--bg-surface);
        border: 1px solid var(--border-medium);
        border-radius: var(--radius-md);
        margin-bottom: 1.25rem;
    }

    .brand-cluster {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }

    .brand-mark {
        width: 34px;
        height: 34px;
        background: var(--accent-vector-bg);
        border: 1px solid var(--accent-vector-border);
        border-radius: var(--radius-sm);
        display: grid;
        place-items: center;
        font-size: 1.15rem;
        color: var(--accent-vector);
        font-weight: 800;
    }

    .brand-title {
        font-family: var(--font-heading);
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .brand-subtitle {
        font-family: var(--font-mono);
        font-size: 0.68rem;
        color: var(--text-muted);
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .telemetry-strip {
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    .telemetry-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.3rem 0.65rem;
        background: var(--bg-elevated);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        font-family: var(--font-mono);
        font-size: 0.72rem;
        color: var(--text-secondary);
    }

    .telemetry-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--text-muted);
    }
    .telemetry-dot.online { 
        background: var(--accent-graph); 
        box-shadow: 0 0 6px rgba(16, 185, 129, 0.6); 
    }
    .telemetry-dot.warning { 
        background: var(--accent-router); 
    }
    .telemetry-dot.offline { 
        background: var(--accent-alert); 
        box-shadow: 0 0 6px rgba(244, 63, 94, 0.4); 
    }

    /* ─── Sidebar Branding & History ────────────────────────────────────── */
    .sidebar-brand-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.2rem 0.25rem 0.8rem;
        font-family: var(--font-heading);
        font-size: 0.95rem;
        font-weight: 700;
        color: var(--text-primary);
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 0.8rem;
    }
    .sidebar-brand-mark {
        color: var(--accent-vector);
        font-size: 1.2rem;
    }
    .sidebar-section-header {
        font-family: var(--font-mono);
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: var(--text-muted);
        margin: 1.2rem 0 0.45rem 0;
        font-weight: 600;
    }
    .chat-group-label {
        margin: 0.85rem 0 0.3rem;
        padding-left: 0.35rem;
        color: var(--text-muted);
        font: 600 0.65rem var(--font-mono);
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .st-key-chat_active_row {
        border-left: 2px solid var(--accent-vector);
        border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
        background: var(--accent-vector-bg);
    }
    .st-key-chat_list {
        max-height: 40vh;
        overflow-y: auto;
        scrollbar-width: thin;
        scrollbar-color: var(--border-medium) transparent;
        padding-right: 0.2rem;
        margin-bottom: 0.5rem;
    }

    /* ─── Cards & Containers ────────────────────────────────────────────── */
    .tech-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-medium);
        border-radius: var(--radius-md);
        padding: 1.25rem;
        margin-bottom: 1rem;
    }

    .tech-card.highlight {
        border-color: var(--accent-vector-border);
        background: linear-gradient(180deg, rgba(56, 189, 248, 0.03) 0%, var(--bg-surface) 100%);
    }

    /* ─── Query Studio: Provenance & Route Badges ──────────────────────── */
    .provenance-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.45rem 0.85rem;
        border-radius: var(--radius-sm);
        margin: 0.5rem 0 0.85rem 0;
        font-family: var(--font-mono);
        font-size: 0.75rem;
    }
    .provenance-bar.vector {
        background: var(--accent-vector-bg);
        border: 1px solid var(--accent-vector-border);
        color: var(--accent-vector);
    }
    .provenance-bar.graph {
        background: var(--accent-graph-bg);
        border: 1px solid var(--accent-graph-border);
        color: var(--accent-graph);
    }
    .route-capsule {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-weight: 600;
    }
    .latency-tag {
        color: var(--text-muted);
        font-size: 0.7rem;
    }

    /* Passage Evidence Card */
    .passage-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        padding: 0.75rem;
        margin-bottom: 0.6rem;
    }
    .passage-meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-family: var(--font-mono);
        font-size: 0.7rem;
        color: var(--accent-vector);
        margin-bottom: 0.35rem;
    }
    .passage-text {
        font-size: 0.78rem;
        color: var(--text-secondary);
        line-height: 1.55;
    }

    /* Triples Catalog Item */
    .triples-item {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0.65rem;
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        margin-bottom: 0.35rem;
        font-family: var(--font-mono);
        font-size: 0.72rem;
    }
    .triple-subj { color: var(--text-primary); font-weight: 600; }
    .triple-rel { color: var(--accent-graph); }
    .triple-obj { color: var(--text-primary); font-weight: 600; }

    /* Pulse animation */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--accent-vector);
        box-shadow: 0 0 8px var(--accent-vector);
        animation: pulse 1.5s infinite;
    }

    /* ─── Eliminate Streamlit Stale / Rerun Fading & Flashing ─────────── */
    /* Streamlit dims elements to opacity ~0.33 with a 200ms transition on every rerun. */
    /* Overriding this eliminates the jarring fade in / fade out effect on updates. */
    [data-stale="true"],
    .stApp [data-stale="true"],
    [data-testid="stAppViewContainer"] [data-stale="true"],
    [data-testid="stAppViewBlockContainer"] [data-stale="true"],
    [data-testid="stMain"] [data-stale="true"],
    [data-testid="stMainBlockContainer"] [data-stale="true"],
    [data-testid="stSidebar"] [data-stale="true"],
    [data-testid="stSidebarContent"] [data-stale="true"],
    [data-testid="stSidebarUserContent"] [data-stale="true"],
    [data-testid="stElementContainer"][data-stale="true"],
    [data-testid="stVerticalBlock"][data-stale="true"],
    [data-testid="stVerticalBlockBorderWrapper"][data-stale="true"],
    [data-testid="stHorizontalBlock"][data-stale="true"],
    [data-testid="stChatMessage"][data-stale="true"],
    [data-testid="stBottom"][data-stale="true"],
    [data-testid="stChatInput"][data-stale="true"],
    .element-container[data-stale="true"],
    .stMarkdown[data-stale="true"],
    div[data-testid="stExpander"][data-stale="true"],
    div[data-testid="stTabs"][data-stale="true"],
    div[data-baseweb="tab-list"][data-stale="true"],
    div[data-baseweb="tab-panel"][data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
        filter: none !important;
    }

    /* Prevent opacity and filter transitions on all element wrappers */
    [data-testid="stElementContainer"],
    [data-testid="stVerticalBlock"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stHorizontalBlock"],
    [data-testid="stAppViewBlockContainer"],
    .element-container,
    .stChatMessage,
    .stMarkdown {
        transition: opacity 0s !important;
    }

    /* Ensure app view remains steady during script execution */
    .stApp[data-test-script-state="running"] [data-stale="true"],
    .stApp[data-test-script-state="running"] [data-testid="stElementContainer"],
    .stApp[data-test-script-state="running"] .element-container {
        opacity: 1 !important;
        transition: none !important;
        filter: none !important;
    }
</style>
""")

# ─── Session State Initialization ─────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "traces" not in st.session_state:
    st.session_state.traces = {}
if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = None
if "conversations" not in st.session_state:
    st.session_state.conversations = None
if "conversations_error" not in st.session_state:
    st.session_state.conversations_error = False
if "rename_target" not in st.session_state:
    st.session_state.rename_target = None
if "delete_confirm_target" not in st.session_state:
    st.session_state.delete_confirm_target = None
if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "auth_error" not in st.session_state:
    st.session_state.auth_error = None
if "prompt_seed" not in st.session_state:
    st.session_state.prompt_seed = ""
if "graph_cache" not in st.session_state:
    st.session_state.graph_cache = None
if "upload_processing" not in st.session_state:
    st.session_state.upload_processing = False
if "upload_message" not in st.session_state:
    st.session_state.upload_message = None
if "suggested_inquiries" not in st.session_state:
    st.session_state.suggested_inquiries = None
if "suggestions_context_key" not in st.session_state:
    st.session_state.suggestions_context_key = None

# ─── API & Helper Utilities ───────────────────────────────────────────────────

def auth_headers() -> dict:
    token = st.session_state.get("access_token")
    return {"Authorization": f"Bearer {token}"} if token else {}

def clear_session():
    st.session_state.access_token = None
    st.session_state.current_user = None
    st.session_state.messages = []
    st.session_state.traces = {}
    st.session_state.active_conversation_id = None
    st.session_state.conversations = None
    st.session_state.conversations_error = False
    st.session_state.rename_target = None
    st.session_state.delete_confirm_target = None
    st.session_state.graph_cache = None
    st.session_state.suggested_inquiries = None
    st.session_state.suggestions_context_key = None

def expire_session():
    clear_session()
    st.session_state.auth_error = "Your session expired. Please sign in again."
    st.rerun()

def save_auth_response(response):
    data = response.json()
    st.session_state.access_token = data["access_token"]
    st.session_state.current_user = data["user"]
    st.session_state.active_conversation_id = None
    st.session_state.messages = []
    st.session_state.traces = {}
    st.session_state.conversations = None
    st.session_state.conversations_error = False
    st.session_state.auth_error = None
    st.session_state.suggested_inquiries = None
    st.session_state.suggestions_context_key = None
    st.rerun()

def response_detail(response) -> str:
    try:
        detail = response.json().get("detail", response.text)
        if isinstance(detail, list):
            return "; ".join(item.get("msg", str(item)) for item in detail)
        return str(detail)
    except Exception:
        return response.text or f"Request failed with status {response.status_code}."

def check_health():
    try:
        resp = requests.get(API_HEALTH, timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None

def refresh_conversations():
    try:
        response = requests.get(API_CONVERSATIONS, headers=auth_headers(), timeout=5)
        if response.status_code == 401:
            expire_session()
        if response.status_code == 200:
            st.session_state.conversations = response.json()
            st.session_state.conversations_error = False
        else:
            st.session_state.conversations = []
            st.session_state.conversations_error = True
    except requests.RequestException:
        st.session_state.conversations = []
        st.session_state.conversations_error = True

def load_conversation(conversation_id: str) -> bool:
    try:
        response = requests.get(
            f"{API_CONVERSATIONS}/{conversation_id}",
            headers=auth_headers(),
            timeout=10,
        )
        if response.status_code == 401:
            expire_session()
        if response.status_code != 200:
            st.sidebar.error(response_detail(response))
            return False
        conversation = response.json()
        messages = conversation.get("messages", [])
        st.session_state.messages = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
        ]
        st.session_state.traces = {
            index: message.get("reasoning_trace", [])
            for index, message in enumerate(messages)
            if message.get("role") == "assistant" and message.get("reasoning_trace")
        }
        st.session_state.active_conversation_id = conversation_id
        st.session_state.rename_target = None
        st.session_state.delete_confirm_target = None
        st.session_state.suggested_inquiries = None
        st.session_state.suggestions_context_key = None
        return True
    except requests.RequestException:
        st.sidebar.error("Couldn't load this conversation.")
        return False

def load_graph_data() -> dict:
    if st.session_state.graph_cache is not None:
        return st.session_state.graph_cache
    if GRAPH_FILE_PATH.exists() and GRAPH_FILE_PATH.stat().st_size > 0:
        try:
            with open(GRAPH_FILE_PATH, encoding="utf-8") as f:
                data = json.load(f)
                st.session_state.graph_cache = data
                return data
        except Exception:
            pass
    return {"nodes": [], "edges": []}

def _get_quick_fallback_suggestions() -> list[str]:
    doc_label = "the ingested documents"
    if GRAPH_FILE_PATH.exists():
        try:
            with open(GRAPH_FILE_PATH, encoding="utf-8") as f:
                g = json.load(f)
                for n in g.get("nodes", []):
                    src = n.get("properties", {}).get("source")
                    if src:
                        doc_label = src
                        break
        except Exception:
            pass

    return [
        f"What are the core technical concepts and methodologies covered in {doc_label}?",
        "How does the dual-retrieval routing mechanism classify queries?",
        "What are the primary relationship triples and dependencies in the knowledge graph?",
    ]

def fetch_suggested_inquiries(force_refresh: bool = False, allow_llm: bool = True) -> list[str]:
    """
    Fetch dynamic, context-aware technical inquiries generated by the local LLM.
    Guarantees zero latency during output generation by only allowing LLM calls
    after output generation completes, on explicit refresh, or when initial state is idle.
    """
    current_key = f"{st.session_state.active_conversation_id}_{len(st.session_state.messages)}_{graph_node_count}"

    # Return cached suggestions if valid and not forcing a refresh
    if (
        not force_refresh
        and st.session_state.suggested_inquiries is not None
        and st.session_state.suggestions_context_key == current_key
    ):
        return st.session_state.suggested_inquiries

    # If already cached and LLM generation is not permitted during this render pass, return cached
    if not allow_llm and st.session_state.suggested_inquiries is not None:
        return st.session_state.suggested_inquiries

    # If LLM generation is not permitted right now, use fast fallback without blocking
    if not allow_llm:
        fallback = _get_quick_fallback_suggestions()
        st.session_state.suggested_inquiries = fallback
        st.session_state.suggestions_context_key = current_key
        return fallback

    try:
        resp = requests.post(
            API_SUGGESTED_INQUIRIES,
            json={
                "conversation_id": st.session_state.active_conversation_id,
                "messages": st.session_state.messages if st.session_state.messages else None,
                "force_refresh": force_refresh,
            },
            headers=auth_headers(),
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            suggestions = data.get("suggestions", [])
            if suggestions:
                st.session_state.suggested_inquiries = suggestions
                st.session_state.suggestions_context_key = current_key
                return suggestions
    except Exception:
        pass

    fallback = _get_quick_fallback_suggestions()
    st.session_state.suggested_inquiries = fallback
    st.session_state.suggestions_context_key = current_key
    return fallback

def ingest_documents(files) -> tuple[bool, str]:
    """Execute multipart document upload to FastAPI ingestion endpoint."""
    if not files:
        return False, "No files selected."
    try:
        files_payload = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in files
        ]
        resp = requests.post(
            API_UPLOAD,
            files=files_payload,
            headers=auth_headers(),
            timeout=60,
        )
        if resp.status_code in (200, 201):
            data = resp.json()
            st.session_state.upload_processing = True
            st.session_state.upload_message = data.get("message", "Files accepted for background processing.")
            st.session_state.graph_cache = None
            st.session_state.suggested_inquiries = None
            st.session_state.suggestions_context_key = None
            return True, data.get("message", "Files accepted for background processing.")
        elif resp.status_code == 401:
            expire_session()
            return False, "Session expired."
        elif resp.status_code == 409:
            return False, response_detail(resp)
        elif resp.status_code == 503:
            return False, response_detail(resp)
        else:
            return False, f"Upload failed: {response_detail(resp)}"
    except requests.ConnectionError:
        return False, "Cannot connect to API backend at localhost:8000."
    except Exception as ex:
        return False, f"Upload error: {ex}"

@st.fragment(run_every="2s")
def render_sidebar_upload_monitor():
    """Isolated background fragment for monitoring document ingestion without full-page reruns."""
    if not st.session_state.get("upload_processing"):
        return
    try:
        s_resp = requests.get(API_UPLOAD_STATUS, headers=auth_headers(), timeout=5)
        if s_resp.status_code == 200:
            status_data = s_resp.json()
            is_processing = status_data.get("is_processing", False)
            stage = status_data.get("stage", "processing")
            progress = float(status_data.get("progress", 0.0))
            current_file = status_data.get("current_file", "")
            error = status_data.get("error")

            if is_processing:
                st.markdown(
                    f'<div style="font-size:0.75rem; color:var(--accent-vector); margin-top:0.4rem;">'
                    f'<span class="pulse-dot" style="display:inline-block; vertical-align:middle; margin-right:4px;"></span> '
                    f'Ingesting: <strong>{html.escape(stage.replace("_", " ").title())}</strong>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if current_file:
                    st.caption(f"File: `{current_file}`")
                st.progress(min(max(progress, 0.0), 1.0))
            else:
                st.session_state.upload_processing = False
                if error:
                    st.error(f"Processing error: {error}", icon=":material/error:")
                    st.session_state.upload_message = None
                else:
                    st.session_state.upload_message = "✅ Ingestion complete! Knowledge base updated."
                    st.session_state.graph_cache = None
                st.rerun()
    except Exception:
        pass

# ─── Auth Page: Split Engineering Gateway ─────────────────────────────────────

def render_auth_page():
    left_col, right_col = st.columns([1.1, 0.9], gap="large")
    
    with left_col:
        st.markdown("""<div style="padding: 2.5rem 1rem 1rem 0;">
<div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:1rem;">
    <div class="brand-mark" style="width:40px; height:40px; font-size:1.4rem;">◈</div>
    <div>
        <h1 style="font-size:1.6rem; margin:0;">Local-Agentic-GraphRAG</h1>
        <div style="font-family:var(--font-mono); font-size:0.75rem; color:var(--text-muted); letter-spacing:0.08em;">AIR-GAPPED ACADEMIC RETRIEVAL WORKBENCH</div>
    </div>
</div>
<p style="font-size:0.95rem; color:var(--text-secondary); line-height:1.65; margin-bottom:2rem;">
    Enterprise-grade Dual-Retrieval Augmented Generation operating entirely on consumer hardware. 
    Combines high-density ChromaDB semantic vectors with structured knowledge graph traversal.
</p>

<div class="tech-card">
    <div style="font-family:var(--font-heading); font-weight:700; font-size:0.9rem; margin-bottom:0.75rem; color:var(--accent-vector);">
        CORE ARCHITECTURAL PILLARS
    </div>
    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:1rem; font-size:0.8rem;">
        <div>
            <strong style="color:var(--text-primary);">⚡ Gemma 4 Router Agent</strong>
            <div style="color:var(--text-muted); font-size:0.74rem; margin-top:0.2rem;">Dynamically routes factual vs relational queries.</div>
        </div>
        <div>
            <strong style="color:var(--text-primary);">🔒 Air-Gapped Execution</strong>
            <div style="color:var(--text-muted); font-size:0.74rem; margin-top:0.2rem;">Zero cloud transmission. All inference via LM Studio.</div>
        </div>
        <div>
            <strong style="color:var(--text-primary);">🕸️ Entity Knowledge Graph</strong>
            <div style="color:var(--text-muted); font-size:0.74rem; margin-top:0.2rem;">Automatic triple extraction for multi-hop reasoning.</div>
        </div>
        <div>
            <strong style="color:var(--text-primary);">🧮 Hardware Optimized</strong>
            <div style="color:var(--text-muted); font-size:0.74rem; margin-top:0.2rem;">Customized context buffers for 4GB VRAM GPUs.</div>
        </div>
    </div>
</div>
</div>""", unsafe_allow_html=True)

    with right_col:
        st.markdown("<div style='padding-top: 2rem;'></div>", unsafe_allow_html=True)
        with st.container():
            if st.session_state.auth_error:
                st.error(st.session_state.auth_error)
                
            tab_signin, tab_signup = st.tabs(["Sign In to Studio", "Create Local Account"])
            
            with tab_signin:
                with st.form("signin_form"):
                    st.markdown("#### Authenticate Session")
                    st.caption("Credentials verified against local encrypted SQLite auth store.")
                    in_email = st.text_input("Operator Email", placeholder="user@local.lan", key="signin_email")
                    in_password = st.text_input("Master Password", type="password", key="signin_password")
                    submit = st.form_submit_button("Launch Workspace", type="primary", width="stretch")
                    
                    if submit:
                        if not in_email.strip() or not in_password:
                            st.warning("Please supply both email and password.")
                        else:
                            try:
                                resp = requests.post(
                                    API_AUTH_SIGNIN,
                                    json={"email": in_email.strip(), "password": in_password},
                                    timeout=10,
                                )
                                if resp.status_code == 200:
                                    save_auth_response(resp)
                                else:
                                    st.error(response_detail(resp))
                            except requests.ConnectionError:
                                st.error("Cannot connect to backend server at localhost:8000.")
                            except Exception as ex:
                                st.error(f"Error: {ex}")

            with tab_signup:
                with st.form("signup_form"):
                    st.markdown("#### Provision Local Operator")
                    new_name = st.text_input("Full Name", placeholder="Alex Vance")
                    new_email = st.text_input("Email", placeholder="alex@local.lan")
                    new_password = st.text_input("Password (min 8 chars)", type="password")
                    confirm_password = st.text_input("Confirm Password", type="password")
                    submit_reg = st.form_submit_button("Register & Initialize", type="primary", width="stretch")
                    
                    if submit_reg:
                        if not new_name.strip() or not new_email.strip() or not new_password:
                            st.warning("All fields are required.")
                        elif len(new_password) < 8:
                            st.warning("Password must be at least 8 characters long.")
                        elif new_password != confirm_password:
                            st.error("Passwords do not match.")
                        else:
                            try:
                                resp = requests.post(
                                    API_AUTH_SIGNUP,
                                    json={"name": new_name.strip(), "email": new_email.strip(), "password": new_password},
                                    timeout=10,
                                )
                                if resp.status_code == 201:
                                    save_auth_response(resp)
                                else:
                                    st.error(response_detail(resp))
                            except Exception as ex:
                                st.error(f"Registration error: {ex}")

# ─── Verification of Authenticated State ──────────────────────────────────────

if st.session_state.access_token:
    try:
        user_res = requests.get(API_AUTH_ME, headers=auth_headers(), timeout=5)
        if user_res.status_code == 200:
            st.session_state.current_user = user_res.json()
            st.session_state.auth_error = None
        else:
            clear_session()
            st.session_state.auth_error = "Session expired or invalid. Please sign in."
    except requests.RequestException:
        pass

if not st.session_state.access_token:
    render_auth_page()
    st.stop()

# Load conversations once per session-state invalidation
if st.session_state.conversations is None:
    refresh_conversations()

# ─── Live Telemetry Probe ─────────────────────────────────────────────────────

health = check_health()
lm_online = health.get("lm_studio", {}).get("running", False) if health else False
db_info = health.get("database", {}) if health else {}
db_ready = db_info.get("ready", False)
graph_node_count = db_info.get("graph_nodes", 0)
graph_edge_count = db_info.get("graph_edges", 0)

# ─── Sidebar Navigation & Controls ───────────────────────────────────────────

with st.sidebar:
    user = st.session_state.get("current_user") or {}
    st.markdown(
        '<div class="sidebar-brand-row">'
        '<span class="sidebar-brand-mark">◈</span>'
        '<span>Local GraphRAG</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    
    # ── Sidebar Document Ingestion (Always Visible & Accessible) ─────────────
    st.markdown('<div class="sidebar-section-header">Knowledge Base</div>', unsafe_allow_html=True)
    
    with st.expander(
        "📄 Document Ingestion", 
        expanded=(not db_ready or st.session_state.upload_processing),
        icon=":material/upload_file:"
    ):
        st.caption("Upload PDF or DOCX files into ChromaDB & NetworkX Knowledge Graph.")
        sidebar_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "doc"],
            accept_multiple_files=True,
            key="sidebar_file_uploader",
            label_visibility="collapsed",
            help="PDF / DOCX files up to 100MB each."
        )
        if sidebar_files:
            st.caption(f"📎 **{len(sidebar_files)} file(s) staged**")
            for sf in sidebar_files:
                st.caption(f"• `{sf.name}` ({sf.size / 1024:.1f} KB)")
            if st.button(
                "Ingest Staged Files",
                key="btn_sidebar_ingest",
                type="primary",
                icon=":material/rocket_launch:",
                width="stretch",
                disabled=not lm_online or st.session_state.upload_processing,
            ):
                success, msg = ingest_documents(sidebar_files)
                if success:
                    st.rerun()
                else:
                    st.error(msg)
        
        # Real-time processing monitor in sidebar (isolated in background fragment)
        if st.session_state.upload_processing:
            render_sidebar_upload_monitor()

    # ── Sidebar Conversations ────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section-header">Conversations</div>', unsafe_allow_html=True)
    if st.button("New chat", icon=":material/add:", key="new_chat", width="stretch"):
        st.session_state.active_conversation_id = None
        st.session_state.messages = []
        st.session_state.traces = {}
        st.session_state.rename_target = None
        st.session_state.delete_confirm_target = None
        st.rerun()

    chat_search = st.text_input(
        "Search chats",
        placeholder="Search chats...",
        label_visibility="collapsed",
        key="chat_search",
    )
    conversations = st.session_state.conversations or []
    if st.session_state.conversations_error:
        st.caption("Couldn't load chats.")
    elif not conversations:
        st.markdown(
            '<div style="padding:0.7rem 0.35rem;color:var(--text-muted);font-size:0.75rem;">'
            "No conversations yet</div>",
            unsafe_allow_html=True,
        )
    else:
        today = datetime.now().date()
        grouped_conversations = {
            "Today": [],
            "Yesterday": [],
            "Previous 7 Days": [],
            "Older": [],
        }
        for conversation in conversations:
            title = conversation.get("title", "")
            if chat_search and chat_search.casefold() not in title.casefold():
                continue
            updated = datetime.fromtimestamp(conversation["updated_at"]).date()
            if updated == today:
                group = "Today"
            elif updated == today - timedelta(days=1):
                group = "Yesterday"
            elif updated >= today - timedelta(days=7):
                group = "Previous 7 Days"
            else:
                group = "Older"
            grouped_conversations[group].append(conversation)

        with st.container(key="chat_list"):
            for group_name, group_conversations in grouped_conversations.items():
                if not group_conversations:
                    continue
                st.markdown(
                    f'<div class="chat-group-label">{group_name}</div>',
                    unsafe_allow_html=True,
                )
                for conversation in group_conversations:
                    conversation_id = conversation["id"]
                    active = conversation_id == st.session_state.active_conversation_id
                    row_context = st.container(
                        key="chat_active_row" if active else f"chat_row_{conversation_id}"
                    )
                    with row_context:
                        title_col, actions_col = st.columns([0.84, 0.16], gap="small")
                        with title_col:
                            if st.button(
                                conversation["title"],
                                key=f"chat_select_{conversation_id}",
                                width="stretch",
                            ):
                                if load_conversation(conversation_id):
                                    st.rerun()
                        with actions_col:
                            with st.popover("⋯", key=f"chat_actions_{conversation_id}"):
                                if st.session_state.rename_target == conversation_id:
                                    renamed_title = st.text_input(
                                        "Rename",
                                        value=conversation["title"],
                                        max_chars=80,
                                        key=f"chat_rename_input_{conversation_id}",
                                    )
                                    if st.button(
                                        "Save",
                                        icon=":material/check:",
                                        key=f"chat_rename_save_{conversation_id}",
                                        width="stretch",
                                    ):
                                        try:
                                            response = requests.patch(
                                                f"{API_CONVERSATIONS}/{conversation_id}",
                                                json={"title": renamed_title},
                                                headers=auth_headers(),
                                                timeout=5,
                                            )
                                            if response.status_code == 401:
                                                expire_session()
                                            if response.status_code == 200:
                                                st.session_state.rename_target = None
                                                refresh_conversations()
                                                st.rerun()
                                            else:
                                                st.sidebar.error(response_detail(response))
                                        except requests.RequestException:
                                            st.sidebar.error("Couldn't rename this conversation.")
                                elif st.button(
                                    "Rename",
                                    icon=":material/edit:",
                                    key=f"chat_rename_{conversation_id}",
                                    width="stretch",
                                ):
                                    st.session_state.rename_target = conversation_id
                                    st.rerun()

                                if st.session_state.delete_confirm_target == conversation_id:
                                    if st.button(
                                        "Confirm delete",
                                        icon=":material/delete_forever:",
                                        key=f"chat_delete_confirm_{conversation_id}",
                                        width="stretch",
                                    ):
                                        try:
                                            response = requests.delete(
                                                f"{API_CONVERSATIONS}/{conversation_id}",
                                                headers=auth_headers(),
                                                timeout=5,
                                            )
                                            if response.status_code == 401:
                                                expire_session()
                                            if response.status_code == 204:
                                                if st.session_state.active_conversation_id == conversation_id:
                                                    st.session_state.active_conversation_id = None
                                                    st.session_state.messages = []
                                                    st.session_state.traces = {}
                                                st.session_state.delete_confirm_target = None
                                                st.session_state.rename_target = None
                                                refresh_conversations()
                                                st.rerun()
                                            else:
                                                st.sidebar.error(response_detail(response))
                                        except requests.RequestException:
                                            st.sidebar.error("Couldn't delete this conversation.")
                                    if st.button(
                                        "Cancel",
                                        key=f"chat_delete_cancel_{conversation_id}",
                                        width="stretch",
                                    ):
                                        st.session_state.delete_confirm_target = None
                                        st.rerun()
                                elif st.button(
                                    "Delete",
                                    icon=":material/delete:",
                                    key=f"chat_delete_{conversation_id}",
                                    width="stretch",
                                ):
                                    st.session_state.delete_confirm_target = conversation_id
                                    st.rerun()

    # ── User Profile & System Status Popover ──────────────────────────────────
    with st.container():
        st.divider()
        name = str(user.get("name", "Operator"))
        with st.popover(
            f"👤  {html.escape(name)}",
            key="profile_menu",
            width="stretch",
        ):
            st.markdown(f"**Operator:** {html.escape(name)}")
            st.caption(f"Email: {user.get('email', 'local@domain')}")
            st.divider()
            st.markdown("**Local Telemetry:**")
            st.markdown(
                f'<div style="font-family:var(--font-mono);font-size:0.72rem;color:var(--text-secondary);line-height:1.8;">'
                f'<div>LM Studio: <strong style="color:{"var(--accent-graph)" if lm_online else "var(--accent-alert)"};">'
                f'{"Online" if lm_online else "Offline"}</strong></div>'
                f'<div>Indexed entities: <strong style="color:var(--text-primary);">{graph_node_count}</strong></div>'
                f'<div>Graph triples: <strong style="color:var(--text-primary);">{graph_edge_count}</strong></div>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.divider()
            if st.button(
                "Sign out",
                key="sign_out",
                icon=":material/logout:",
                width="stretch",
            ):
                try:
                    requests.post(API_AUTH_LOGOUT, headers=auth_headers(), timeout=5)
                except requests.RequestException:
                    pass
                clear_session()
                st.rerun()

# ─── Top Global Application Shell Bar ─────────────────────────────────────────

lm_dot_class = "online" if lm_online else "offline"
lm_label = "LM Studio Online" if lm_online else "LM Studio Offline"
db_label = f"Graph: {graph_node_count} nodes · {graph_edge_count} triples" if db_ready else "Index Empty"

st.html(f"""
<div class="app-shell-header">
    <div class="brand-cluster">
        <div class="brand-mark">◈</div>
        <div>
            <div class="brand-title">Local-Agentic-GraphRAG Studio</div>
            <div class="brand-subtitle">Air-Gapped Academic Multi-Agent RAG Engine</div>
        </div>
    </div>
    <div class="telemetry-strip">
        <div class="telemetry-pill">
            <span class="telemetry-dot {lm_dot_class}"></span>
            <span>{lm_label}</span>
        </div>
        <div class="telemetry-pill">
            <span class="telemetry-dot {'online' if db_ready else 'warning'}"></span>
            <span>{db_label}</span>
        </div>
    </div>
</div>
""")

# ─── Master Workspace Navigation Tabs ─────────────────────────────────────────

tab_query, tab_graph = st.tabs([
    "Query Studio",
    "Knowledge Graph Explorer",
])

# ═══════════════════════════════════════════════════════════════════════════════
#  WORKSPACE 1: QUERY STUDIO
# ═══════════════════════════════════════════════════════════════════════════════

with tab_query:
    st.markdown("""
    <div style="margin-bottom: 0.8rem;">
        <h3 style="font-size:1.15rem; margin-bottom:0.2rem;">Dual-Retrieval Reasoning Workspace</h3>
        <p style="color:var(--text-secondary); font-size:0.85rem; margin:0;">
            Gemma 4 dynamically routes academic questions between dense semantic vectors (ChromaDB) and relational knowledge graph triples.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if not lm_online:
        st.warning(
            "⚠️ **LM Studio is offline.** Please launch LM Studio at `http://localhost:1234/v1` "
            "with `google/gemma-4-e4b` and `text-embedding-nomic-embed-text-v1.5` loaded.",
            icon=":material/warning:"
        )

    if not db_ready:
        st.info(
            "ℹ️ **No documents indexed yet.** Use the **Document Ingestion** tool in the side panel to upload PDF or DOCX documents.",
            icon=":material/info:"
        )

    # ── Upload Status Notification Banner ────────────────────────────────────
    if st.session_state.upload_message:
        st.success(st.session_state.upload_message, icon=":material/check_circle:")

    # ── Empty State & Suggested Technical Inquiries ──────────────────────────
    if not st.session_state.messages:
        st.markdown("""
        <div class="tech-card" style="text-align:center; padding: 2.2rem 1.5rem; background: var(--bg-surface); margin-top:0.8rem;">
            <div style="font-size: 1.8rem; color:var(--accent-vector); margin-bottom:0.4rem;">◈</div>
            <h4 style="margin-bottom:0.25rem;">Ready for Investigation</h4>
            <p style="color:var(--text-muted); font-size:0.85rem; max-width:540px; margin: 0 auto 1.2rem auto;">
                Ask technical and conceptual questions. The query router analyzes whether to traverse semantic passages or relational concept triples.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        hdr_col, ref_col = st.columns([0.88, 0.12], vertical_alignment="center")
        with hdr_col:
            st.markdown(
                "<div style='font-family:var(--font-mono); font-size:0.72rem; color:var(--text-muted); margin-bottom:0.4rem; font-weight:600;'>SUGGESTED TECHNICAL INQUIRIES:</div>",
                unsafe_allow_html=True,
            )
        with ref_col:
            if st.button("Refresh", key="refresh_sug_empty", icon=":material/refresh:", width="stretch", help="Generate fresh inquiries with LLM"):
                with st.spinner("Generating fresh inquiries..."):
                    fetch_suggested_inquiries(force_refresh=True, allow_llm=True)
                st.rerun()

        # If a seed query is pending, do not run LLM calls that delay query execution
        is_query_pending = bool(st.session_state.prompt_seed)
        empty_suggestions = fetch_suggested_inquiries(
            allow_llm=not is_query_pending and (st.session_state.suggested_inquiries is None)
        )
        if empty_suggestions:
            cols = st.columns(len(empty_suggestions))
            for idx, (col, q) in enumerate(zip(cols, empty_suggestions, strict=True)):
                with col:
                    if st.button(q, key=f"sug_empty_{idx}", width="stretch"):
                        st.session_state.prompt_seed = q
                        st.rerun()

    # ── Render Conversation Messages with Inline Provenance ──────────────────
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # If assistant message has trace metadata
            if msg["role"] == "assistant" and i in st.session_state.traces:
                trace_list = st.session_state.traces[i]
                route_used = "vector"
                total_latency = 0.0
                
                for step in trace_list:
                    if step.get("step") == "classify_query":
                        route_used = step.get("route_chosen", "vector")
                    total_latency += step.get("latency_sec", 0.0)

                route_label = "Vector Semantic Search (ChromaDB)" if route_used == "vector" else "Knowledge Graph Traversal (NetworkX)"
                badge_class = "vector" if route_used == "vector" else "graph"
                icon = "⊞" if route_used == "vector" else "☊"

                st.markdown(f"""
                <div class="provenance-bar {badge_class}">
                    <div class="route-capsule">
                        <span>{icon}</span>
                        <span>Provenance: {route_label}</span>
                    </div>
                    <div class="latency-tag">Total Pipeline Latency: {round(total_latency, 2)}s</div>
                </div>
                """, unsafe_allow_html=True)

                with st.expander("🔍 Deep Trace & Provenance Inspector", expanded=False):
                    tab_t1, tab_t2, tab_t3 = st.tabs(["Pipeline Steps", "Retrieved Evidence", "Routing Agent Output"])
                    
                    with tab_t1:
                        for s in trace_list:
                            step_name = s.get("step", "").replace("_", " ").title()
                            st.markdown(f"""
                            <div class="tech-card" style="padding:0.65rem 0.85rem; margin-bottom:0.5rem; border-left:3px solid var(--accent-vector);">
                                <div style="font-family:var(--font-heading); font-size:0.82rem; font-weight:600; color:var(--text-primary);">{step_name}</div>
                                <div style="font-size:0.75rem; color:var(--text-secondary); margin-top:0.15rem;">{s.get('description', '')}</div>
                                <div style="font-family:var(--font-mono); font-size:0.68rem; color:var(--text-muted); margin-top:0.25rem;">Execution: {s.get('latency_sec', 0)}s</div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                    with tab_t2:
                        for s in trace_list:
                            if s.get("step") == "retrieve_vector" and s.get("sources"):
                                st.markdown(f"**Retrieved {len(s['sources'])} Semantic Chunks:**")
                                for doc in s["sources"]:
                                    st.markdown(f"""
                                    <div class="passage-card">
                                        <div class="passage-meta">
                                            <span>📄 {doc.get('source', 'Unknown')} (Page {doc.get('page', '?')})</span>
                                            <span>Score: {doc.get('score', 'N/A')}</span>
                                        </div>
                                        <div class="passage-text">{doc.get('preview', '')}</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                            elif s.get("step") == "retrieve_graph" and s.get("triples"):
                                st.markdown(f"**Discovered {len(s['triples'])} Relationship Triples:**")
                                for t in s["triples"]:
                                    st.markdown(f"""
                                    <div class="triples-item">
                                        <span class="triple-subj">{t.get('source','')}</span>
                                        <span class="triple-rel">──({t.get('relation','')})──▶</span>
                                        <span class="triple-obj">{t.get('target','')}</span>
                                    </div>
                                    """, unsafe_allow_html=True)

                    with tab_t3:
                        for s in trace_list:
                            if s.get("step") == "classify_query":
                                st.caption("Raw classification token emitted by Gemma 4:")
                                st.code(s.get("llm_raw_output", s.get("route_chosen", "")), language="text")

    # ── Contextual Follow-Up Suggestions for Active Conversation ─────────────
    if st.session_state.messages and not st.session_state.upload_processing:
        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        hdr_col, ref_col = st.columns([0.88, 0.12], vertical_alignment="center")
        with hdr_col:
            st.markdown(
                "<div style='font-family:var(--font-mono); font-size:0.72rem; color:var(--text-muted); margin-bottom:0.4rem; font-weight:600;'>SUGGESTED TECHNICAL INQUIRIES:</div>",
                unsafe_allow_html=True,
            )
        with ref_col:
            if st.button("Refresh", key="refresh_sug_active", icon=":material/refresh:", width="stretch", help="Generate fresh follow-up inquiries with LLM"):
                with st.spinner("Generating follow-up inquiries..."):
                    fetch_suggested_inquiries(force_refresh=True, allow_llm=True)
                st.rerun()

        # In active conversation, during page render read cached suggestions without blocking output generation
        active_suggestions = fetch_suggested_inquiries(allow_llm=False)
        if active_suggestions:
            cols = st.columns(len(active_suggestions))
            for idx, (col, q) in enumerate(zip(cols, active_suggestions, strict=True)):
                with col:
                    if st.button(q, key=f"sug_active_{idx}", width="stretch"):
                        st.session_state.prompt_seed = q
                        st.rerun()

    # ── Interactive Chat Input ───────────────────────────────────────────────
    chat_prompt = st.chat_input(
        "Enter your academic inquiry (e.g., 'What is GraphRAG and how do triples connect?')..."
    )
    if st.session_state.prompt_seed:
        chat_prompt = st.session_state.prompt_seed
        st.session_state.prompt_seed = ""

    if chat_prompt:
        st.session_state.messages.append({"role": "user", "content": chat_prompt})
        with st.chat_message("user"):
            st.markdown(chat_prompt)

        with st.chat_message("assistant"):
            answer_holder = st.empty()
            answer_text = ""
            stream_complete = False
            stream_error = None
            trace_payload = []
            
            with st.spinner("Agent routing & retrieving..."):
                try:
                    t_start = time.time()
                    with requests.post(
                        API_QUERY,
                        json={
                            "query": chat_prompt,
                            "conversation_id": st.session_state.active_conversation_id,
                        },
                        headers={**auth_headers(), "Accept": "text/event-stream"},
                        timeout=300,
                        stream=True,
                    ) as resp:
                        if resp.status_code == 200:
                            event_name = None
                            event_lines = []
                            for line in resp.iter_lines(decode_unicode=True, chunk_size=1):
                                if isinstance(line, bytes):
                                    line = line.decode("utf-8")
                                if line.startswith("event: "):
                                    event_name = line[7:].strip()
                                elif line.startswith("data: "):
                                    event_lines.append(line[6:])
                                elif not line and event_name:
                                    parsed = json.loads("\n".join(event_lines))
                                    if event_name == "token":
                                        answer_text += parsed["text"]
                                        answer_holder.markdown(answer_text)
                                    elif event_name == "complete":
                                        trace_payload = parsed.get("reasoning_trace", [])
                                        st.session_state.active_conversation_id = parsed.get(
                                            "conversation_id",
                                            st.session_state.active_conversation_id,
                                        )
                                        stream_complete = True
                                        break
                                    elif event_name == "error":
                                        stream_error = parsed
                                        break
                                    event_name = None
                                    event_lines = []

                            if stream_complete:
                                msg_idx = len(st.session_state.messages)
                                st.session_state.traces[msg_idx] = trace_payload
                                st.session_state.messages.append({"role": "assistant", "content": answer_text.strip()})
                                refresh_conversations()

                                # ── OUTPUT GENERATION COMPLETE ──
                                # Now that output generation has finished, update suggested technical inquiries
                                with st.spinner("Updating suggested inquiries..."):
                                    fetch_suggested_inquiries(force_refresh=True, allow_llm=True)
                                st.rerun()
                            elif stream_error:
                                st.error(f"Inference error: {stream_error}")
                                refresh_conversations()
                        elif resp.status_code == 401:
                            expire_session()
                        else:
                            st.error(f"Engine error ({resp.status_code}): {response_detail(resp)}")
                except requests.ConnectionError:
                    st.error("Connection lost to API backend at localhost:8000.")
                except Exception as ex:
                    st.error(f"Unexpected generation exception: {ex}")


# ═══════════════════════════════════════════════════════════════════════════════
#  WORKSPACE 2: KNOWLEDGE GRAPH EXPLORER (INTERACTIVE CANVAS & TRIPLES)
# ═══════════════════════════════════════════════════════════════════════════════

@st.fragment
def render_knowledge_graph_tab():
    st.markdown("""
    <div style="margin-bottom: 1rem;">
        <h3 style="font-size:1.15rem; margin-bottom:0.2rem;">Interactive Knowledge Graph Visualizer</h3>
        <p style="color:var(--text-secondary); font-size:0.85rem; margin:0;">
            Explore entity concepts, relation topology, and multi-hop triples extracted from academic documents.
        </p>
    </div>
    """, unsafe_allow_html=True)

    graph_data = load_graph_data()
    all_nodes = graph_data.get("nodes", [])
    all_edges = graph_data.get("edges", [])

    if not all_nodes:
        st.info("No knowledge graph is available on disk. Use the 'Document Ingestion' tab or sidebar to index documents.")
    else:
        ctrl1, ctrl2, ctrl3 = st.columns([1.5, 1.2, 1])
        with ctrl1:
            search_query = st.text_input("Search Concept Entity", placeholder="e.g. Local GraphRAG, Dual-Retrieval...", label_visibility="collapsed")
        with ctrl2:
            all_relations = sorted(list(set(e.get("relation", "") for e in all_edges if e.get("relation"))))
            rel_filter = st.selectbox("Filter Relation Type", ["All Relations"] + all_relations, label_visibility="collapsed")
        with ctrl3:
            st.markdown(f"""
            <div style="padding:0.4rem; font-family:var(--font-mono); font-size:0.75rem; text-align:right; color:var(--text-secondary);">
                Active: <strong style="color:var(--accent-graph);">{len(all_nodes)}</strong> nodes · <strong style="color:var(--accent-graph);">{len(all_edges)}</strong> edges
            </div>
            """, unsafe_allow_html=True)

        filtered_edges = all_edges
        if rel_filter != "All Relations":
            filtered_edges = [e for e in all_edges if e.get("relation") == rel_filter]

        graph_json_str = json.dumps({
            "nodes": [{"id": n["id"], "label": n["label"], "source": n.get("properties", {}).get("source", "")} for n in all_nodes],
            "edges": [{"source": e["source"], "target": e["target"], "relation": e.get("relation", "")} for e in filtered_edges],
            "search": search_query.strip().lower()
        })

        graph_canvas_template = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <style>
        body { margin: 0; padding: 0; overflow: hidden; background: #121721; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; user-select: none; }
        #graphCanvas { display: block; width: 100vw; height: 540px; cursor: grab; }
        #graphCanvas:active { cursor: grabbing; }
        #hud { position: absolute; top: 12px; left: 14px; background: rgba(18, 23, 33, 0.85); border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 6px; padding: 6px 12px; color: #94a3b8; font-size: 11px; font-family: monospace; pointer-events: none; }
        #details { position: absolute; bottom: 12px; right: 14px; background: rgba(26, 34, 50, 0.95); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 6px; padding: 10px 14px; color: #f1f5f9; font-size: 12px; max-width: 320px; display: none; }
    </style>
</head>
<body>
    <div id="hud">Scroll: Zoom | Drag: Pan | Click Node: Inspect</div>
    <div id="details"></div>
    <canvas id="graphCanvas"></canvas>

    <script>
        const data = __GRAPH_DATA__;
        const canvas = document.getElementById('graphCanvas');
        const ctx = canvas.getContext('2d');
        const detailsBox = document.getElementById('details');

        let width = canvas.width = (window.innerWidth && window.innerWidth > 300) ? window.innerWidth : 960;
        let height = canvas.height = 540;

        const nodes = [];
        const nodeMap = {};
        
        data.nodes.forEach((n, i) => {
            const angle = (i / Math.max(data.nodes.length, 1)) * Math.PI * 2;
            const spread = 150 + (i % 4) * 45;
            const node = {
                id: n.id,
                label: n.label,
                source: n.source,
                x: (width / 2) + Math.cos(angle) * spread,
                y: (height / 2) + Math.sin(angle) * spread,
                vx: 0,
                vy: 0,
                radius: 7,
                connections: 0
            };
            nodes.push(node);
            nodeMap[n.id] = node;
        });

        data.edges.forEach(e => {
            if (nodeMap[e.source]) nodeMap[e.source].connections++;
            if (nodeMap[e.target]) nodeMap[e.target].connections++;
        });

        nodes.forEach(n => {
            n.radius = Math.min(16, 6 + n.connections * 1.5);
        });

        let transform = { x: 0, y: 0, k: 1 };
        let isDragging = false;
        let startPan = { x: 0, y: 0 };
        let selectedNode = null;

        function simulate() {
            if (window.innerWidth && window.innerWidth > 300 && canvas.width !== window.innerWidth) {
                width = canvas.width = window.innerWidth;
            }
            for (let i = 0; i < nodes.length; i++) {
                for (let j = i + 1; j < nodes.length; j++) {
                    const dx = nodes[j].x - nodes[i].x;
                    const dy = nodes[j].y - nodes[i].y;
                    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
                    if (dist < 220) {
                        const force = (220 - dist) / dist * 0.04;
                        nodes[i].vx -= dx * force;
                        nodes[i].vy -= dy * force;
                        nodes[j].vx += dx * force;
                        nodes[j].vy += dy * force;
                    }
                }
            }

            data.edges.forEach(e => {
                const s = nodeMap[e.source];
                const t = nodeMap[e.target];
                if (s && t) {
                    const dx = t.x - s.x;
                    const dy = t.y - s.y;
                    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
                    const force = (dist - 90) * 0.015;
                    s.vx += dx / dist * force;
                    s.vy += dy / dist * force;
                    t.vx -= dx / dist * force;
                    t.vy -= dy / dist * force;
                }
            });

            nodes.forEach(n => {
                if (n !== selectedNode) {
                    n.x += n.vx;
                    n.y += n.vy;
                    n.vx *= 0.82;
                    n.vy *= 0.82;
                }
            });
        }

        function render() {
            simulate();
            ctx.clearRect(0, 0, width, height);
            ctx.save();
            ctx.translate(transform.x, transform.y);
            ctx.scale(transform.k, transform.k);

            data.edges.forEach(e => {
                const s = nodeMap[e.source];
                const t = nodeMap[e.target];
                if (!s || !t) return;

                const isConnected = selectedNode && (selectedNode.id === s.id || selectedNode.id === t.id);
                ctx.beginPath();
                ctx.moveTo(s.x, s.y);
                ctx.lineTo(t.x, t.y);
                ctx.strokeStyle = isConnected ? '#38bdf8' : 'rgba(148, 163, 184, 0.18)';
                ctx.lineWidth = isConnected ? 2 : 1;
                ctx.stroke();

                if (isConnected || transform.k > 1.2) {
                    const mx = (s.x + t.x) / 2;
                    const my = (s.y + t.y) / 2;
                    ctx.fillStyle = isConnected ? '#38bdf8' : '#64748b';
                    ctx.font = '9px sans-serif';
                    ctx.textAlign = 'center';
                    ctx.fillText(e.relation, mx, my - 3);
                }
            });

            nodes.forEach(n => {
                const isSelected = selectedNode && selectedNode.id === n.id;
                const isMatch = data.search && n.label.toLowerCase().includes(data.search);

                ctx.beginPath();
                ctx.arc(n.x, n.y, n.radius + (isSelected ? 3 : 0), 0, Math.PI * 2);

                if (isSelected) {
                    ctx.fillStyle = '#38bdf8';
                    ctx.shadowColor = '#38bdf8';
                    ctx.shadowBlur = 12;
                } else if (isMatch) {
                    ctx.fillStyle = '#fbbf24';
                    ctx.shadowColor = '#fbbf24';
                    ctx.shadowBlur = 10;
                } else if (n.connections > 2) {
                    ctx.fillStyle = '#10b981';
                    ctx.shadowBlur = 0;
                } else {
                    ctx.fillStyle = '#64748b';
                    ctx.shadowBlur = 0;
                }
                ctx.fill();
                ctx.shadowBlur = 0;

                ctx.strokeStyle = '#121721';
                ctx.lineWidth = 2;
                ctx.stroke();

                ctx.fillStyle = isSelected ? '#f1f5f9' : (isMatch ? '#fbbf24' : '#cbd5e1');
                ctx.font = isSelected ? 'bold 11px sans-serif' : '10px sans-serif';
                ctx.textAlign = 'center';
                ctx.fillText(n.label, n.x, n.y + n.radius + 12);
            });

            ctx.restore();
            requestAnimationFrame(render);
        }

        render();

        function getNodeAt(x, y) {
            const wx = (x - transform.x) / transform.k;
            const wy = (y - transform.y) / transform.k;
            for (let n of nodes) {
                const dx = n.x - wx;
                const dy = n.y - wy;
                if (Math.sqrt(dx * dx + dy * dy) <= n.radius + 4) return n;
            }
            return null;
        }

        canvas.addEventListener('mousedown', e => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const node = getNodeAt(mx, my);

            if (node) {
                selectedNode = node;
                showDetails(node);
            } else {
                isDragging = true;
                startPan = { x: e.clientX - transform.x, y: e.clientY - transform.y };
            }
        });

        window.addEventListener('mousemove', e => {
            if (selectedNode) {
                const rect = canvas.getBoundingClientRect();
                selectedNode.x = (e.clientX - rect.left - transform.x) / transform.k;
                selectedNode.y = (e.clientY - rect.top - transform.y) / transform.k;
            } else if (isDragging) {
                transform.x = e.clientX - startPan.x;
                transform.y = e.clientY - startPan.y;
            }
        });

        window.addEventListener('mouseup', () => {
            selectedNode = null;
            isDragging = false;
        });

        canvas.addEventListener('wheel', e => {
            e.preventDefault();
            const factor = e.deltaY > 0 ? 0.9 : 1.1;
            transform.k = Math.max(0.2, Math.min(3, transform.k * factor));
        });

        function escapeHtml(str) {
            return String(str ?? '')
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }

        function showDetails(node) {
            const incoming = data.edges
                .filter(e => e.target === node.id)
                .map(e => escapeHtml(nodeMap[e.source] ? nodeMap[e.source].label : '?') + ' [' + escapeHtml(e.relation) + ']');
            const outgoing = data.edges
                .filter(e => e.source === node.id)
                .map(e => '[' + escapeHtml(e.relation) + '] ➔ ' + escapeHtml(nodeMap[e.target] ? nodeMap[e.target].label : '?'));
            
            detailsBox.innerHTML = '<div style="font-weight:bold; color:#38bdf8; margin-bottom:4px;">' + escapeHtml(node.label) + '</div>' +
                '<div style="font-size:10px; color:#94a3b8; margin-bottom:6px;">Source Doc: ' + escapeHtml(node.source || 'Local Document') + '</div>' +
                '<div style="font-size:11px; color:#cbd5e1;">Connections: <strong>' + Number(node.connections || 0) + '</strong></div>' +
                (outgoing.length ? '<div style="font-size:10px; color:#10b981; margin-top:4px;">Outgoing: ' + outgoing.slice(0,3).join(', ') + '</div>' : '') +
                (incoming.length ? '<div style="font-size:10px; color:#f59e0b; margin-top:2px;">Incoming: ' + incoming.slice(0,3).join(', ') + '</div>' : '');
            detailsBox.style.display = 'block';
        }
    </script>
</body>
</html>"""
        graph_canvas_html = graph_canvas_template.replace("__GRAPH_DATA__", graph_json_str)
        components.html(graph_canvas_html, height=560)

        # Relationship Triples Catalog Table
        st.markdown("<h4 style='font-size:0.95rem; margin-top:1.5rem;'>Extracted Knowledge Graph Triples Catalog</h4>", unsafe_allow_html=True)
        node_lookup = {n["id"]: n["label"] for n in all_nodes}
        triples_data = []
        for e in filtered_edges:
            s_label = node_lookup.get(e.get("source", ""), e.get("source", ""))
            t_label = node_lookup.get(e.get("target", ""), e.get("target", ""))
            triples_data.append({
                "Subject (Source Entity)": s_label,
                "Predicate (Relation)": e.get("relation", ""),
                "Object (Target Entity)": t_label,
            })
        st.dataframe(triples_data, hide_index=True)

with tab_graph:
    render_knowledge_graph_tab()


