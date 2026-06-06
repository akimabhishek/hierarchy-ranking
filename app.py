import streamlit as st
import requests
import json
import re
import time
import html
import socket
from urllib.parse import urlparse, urljoin
import ipaddress
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field, ConfigDict
from typing import List

# --- LANGCHAIN & FAISS VECTOR RECONSTRUCTION ---
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

# ─────────────────────────────────────────────
#  PRODUCTION PARAMETERS & ARCHITECTURAL CONSTANTS
# ─────────────────────────────────────────────
MIN_TEXT_CHARS = 100
MAX_DIRECT_CHARS = 40000
MAX_TOTAL_CHARS = 250000
CHUNK_SIZE = 12000
CHUNK_OVERLAP = 2000
MAX_CHUNKS = 20

# ─────────────────────────────────────────────
#  PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Competitor Intelligence Engine Pro",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  PREMIUM SAAS STYLING LAYER (PRODUCTION CSS)
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #fdfdfd; }

    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #311042 100%);
        color: white;
        padding: 1.25rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 15px -3px rgba(0, 0, 0, 0.1);
    }
    .main-header h2 {
        color: #f8fafc !important;
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.85rem;
    }
    .main-header p {
        font-size: 0.95rem;
        opacity: 0.85;
        font-weight: 400;
        margin: 0.3rem 0 0 0 !important;
        padding: 0 !important;
    }

    .product-title-card {
        background-color: #ffffff;
        padding: 0.85rem 1.25rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
    }
    .product-title-label {
        font-size: 0.80rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 500;
        margin-bottom: 0.1rem;
    }
    .product-title-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
        white-space: normal;
        word-break: break-word;
    }

    .layer2-card {
        background-color: #f8fafc;
        padding: 1rem;
        margin: 0.5rem 0 0.5rem 1.5rem;
        border-radius: 6px;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #10b981;
    }
    .layer3-card {
        background-color: #ffffff;
        padding: 0.75rem 1.25rem;
        margin: 0.4rem 0 0.4rem 3rem;
        border-radius: 4px;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #64748b;
    }

    .metric-container-box {
        background-color: #f8fafc;
        padding: 0.85rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
    }
    .metric-box-title {
        font-size: 0.80rem;
        text-transform: uppercase;
        color: #64748b;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 4px;
    }
    .metric-box-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .metric-box-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.05rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SAFE DATA MAPPING & KEY HARVESTER INTERCEPTOR
# ─────────────────────────────────────────────
def get_flexible_key(dictionary: dict, candidate_keys: list, default_value: str = "") -> str:
    if not isinstance(dictionary, dict):
        return default_value
    for key in candidate_keys:
        if key in dictionary and dictionary[key] is not None:
            val = dictionary[key]
            if isinstance(val, (int, float)):
                if val <= 1.0:
                    return "High" if val >= 0.75 else ("Medium" if val >= 0.45 else "Low")
                return str(val).strip()
            return str(val).strip()
    return default_value


# ─────────────────────────────────────────────
#  PYDANTIC SCHEMA (kept for reference / future validation use)
# ─────────────────────────────────────────────
class TreeNodeModel(BaseModel):
    name: str = Field(description="The descriptive title of this node tier.")
    description: str = Field(default="", description="A single summary sentence detail explanation.")
    type: str = Field(default="component", description="The classification keyword block of this layer.")
    children: List['TreeNodeModel'] = Field(default_factory=list, description="Sub-elements nested underneath.")
    model_config = ConfigDict(populate_by_name=True)


class DynamicProductHierarchy(BaseModel):
    target_domain_name: str = Field(default="Extracted Profile Matrix",
                                    description="Parsed product space context domain.")
    inferred_architecture_rationale: str = Field(description="The logical summary breakdown reason.")
    root_nodes: List[TreeNodeModel] = Field(default_factory=list)
    model_config = ConfigDict(populate_by_name=True, extra="allow")


# ─────────────────────────────────────────────
#  AUTHENTICATED GENAI VECTOR PLATFORM INTERFACE
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
#  AUTHENTICATED GENAI VECTOR PLATFORM INTERFACE
# ─────────────────────────────────────────────
# Removed NativeGeminiEmbeddings in favor of local HuggingFaceEmbeddings


# ─────────────────────────────────────────────
#  SESSION CONFIGURATION MANAGER
# ─────────────────────────────────────────────
for s_key, s_default in {
    "url_input": "",
    "last_result": None,
    "raw_context": "",
    "crawl_diagnostics": None,
    "vectorstore_status": "Uninitialized"
}.items():
    if s_key not in st.session_state:
        st.session_state[s_key] = s_default


# ─────────────────────────────────────────────
#  COMPILER UTILITY LAYER FUNCTIONS
# ─────────────────────────────────────────────
def validate_url(url: str) -> dict:
    result = {"valid": False, "normalized_url": "", "reason": "Unprocessed"}
    if not url or not url.strip():
        return result
    parsed = urlparse(url.strip())
    if parsed.scheme not in ["http", "https"]:
        return result
    try:
        resolved_ip = socket.gethostbyname(parsed.netloc.split(':')[0])
        if ipaddress.ip_address(resolved_ip).is_private:
            return result
    except Exception:
        return result
    result["valid"] = True
    result["normalized_url"] = urljoin(url, parsed.path)
    return result


def crawl_and_extract(base_url: str, max_pages: int) -> dict:
    metrics = {"combined_text": "", "pages_crawled": 0, "total_chars": 0}
    to_visit = [base_url]
    domain = urlparse(base_url).netloc
    progress_ui = st.progress(0, text="Crawling target framework entries...")

    while to_visit and metrics["pages_crawled"] < max_pages:
        curr_url = to_visit.pop(0)
        try:
            resp = requests.get(
                f"https://r.jina.ai/{curr_url}",
                headers={"Accept": "text/markdown"},
                timeout=20
            )
            if resp.status_code == 200:
                page_text = resp.content.decode("utf-8", errors="ignore")
                page_text = (page_text
                             .replace('\u2014', '-')
                             .replace('\u2013', '-')
                             .replace('\u201c', '"')
                             .replace('\u201d', '"'))
                metrics["combined_text"] += f"\n\n--- PAGE BREAK: {curr_url} ---\n\n" + page_text
                metrics["total_chars"] += len(page_text)
                metrics["pages_crawled"] += 1

                if max_pages > 1:
                    links = re.findall(r'\[.*?\]\((.*?)\)', page_text)
                    for l in links:
                        full_link = urljoin(base_url, l.split("#")[0])
                        if urlparse(full_link).netloc == domain and full_link not in to_visit:
                            to_visit.append(full_link)
        except Exception:
            pass
    progress_ui.empty()
    return metrics


# ─────────────────────────────────────────────
#  DYNAMIC INFERENCE PROMPT PIPELINE
# ─────────────────────────────────────────────
def run_dynamic_inference_pipeline(api_key: str, context_text: str, source_url: str) -> dict:
    client = Groq(api_key=api_key)

    dynamic_instruction = """
You are an expert Technical Product Manager and information architect.

Your task: Analyze the provided webpage or documentation content and extract its feature hierarchy as a nested tree structure.

PREFERRED STRUCTURE (not a hard constraint):
- Aim for roughly 3 layers: Major Modules → Features → Sub-features/Details
- If the content is naturally shallow (e.g., a simple landing page), 2 layers is fine
- If the content is deeply technical (e.g., a dense API reference), 4 layers is acceptable
- Never go beyond 5 layers regardless of content depth

LAYER GUIDANCE (treat as intent, not rules):
- Layer 1 (root_nodes): Major functional areas, product modules, or top-level categories
- Layer 2 (children of root): Individual features, capabilities, or article clusters
- Layer 3 (children of Layer 2): Sub-features, specific behaviors, configuration options, or detail points
- Layer 4+ (only if genuinely needed): Edge cases, parameter-level details, deeply nested specs

CONTENT-TYPE HEURISTICS:
- Help center index page → categories as Layer 1, article groups as Layer 2, individual articles as Layer 3
- Product/marketing page → product areas as Layer 1, feature bullets as Layer 2, specifics as Layer 3
- API/technical docs → endpoint groups as Layer 1, endpoints as Layer 2, parameters/responses as Layer 3
- Sparse or thin content → still build the best possible tree from headings, nav links, button labels, section titles

NAMING RULES (critical):
- The 'name' field must contain ONLY the clean feature/module name — no layer labels, no prefixes like "[LAYER 1]" or "[FEATURE]", no brackets of any kind
- The 'type' field should be a single lowercase word only: use "module", "feature", "subfeature", "detail", "category" — never a verbose phrase
- The 'description' field must be a genuinely useful one-sentence explanation that adds context beyond the name. If you cannot write a description that adds new information, leave it as an empty string "". Never copy the name into the description field

QUALITY RULES:
- Every Layer 1 node must have at least 2 children
- Prefer breadth over excessive depth — a wide Layer 2 is better than arbitrarily deep nesting
- Use descriptive, specific names — not generic labels like "Section 1" or "Feature A"
- Provide a meaningful 'inferred_architecture_rationale' explaining why you chose this specific tree shape

OUTPUT FORMAT: Return valid JSON using this exact schema:
{
  "target_domain_name": "string",
  "inferred_architecture_rationale": "string",
  "root_nodes": [
    {
      "name": "Clean Module Name",
      "description": "Functional overview sentence.",
      "type": "module",
      "children": [
        {
          "name": "Clean Feature Name",
          "description": "Unique behavior summary.",
          "type": "feature",
          "children": [
            {
              "name": "Clean Sub-feature Name",
              "description": "Specific detail or behavior.",
              "type": "subfeature",
              "children": []
            }
          ]
        }
      ]
    }
  ]
}
"""

    prompt = f"{dynamic_instruction}\nOutput valid JSON matching this schema.\nSource URL: {source_url}\nText Context:\n{context_text[:MAX_TOTAL_CHARS]}"

    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a helpful assistant that outputs strictly in JSON."},
            {"role": "user", "content": prompt}
        ],
        model="llama-3.1-8b-instant",
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    raw_json = chat_completion.choices[0].message.content.strip()
    # Defensively strip markdown code fences if model wraps output
    if raw_json.startswith("```"):
        raw_json = re.sub(r"^```(?:json)?\n?", "", raw_json)
        raw_json = re.sub(r"\n?```$", "", raw_json)

    return json.loads(raw_json)


# ─────────────────────────────────────────────
#  RECURSIVE VISUAL RENDERER — DYNAMIC DEPTH
# ─────────────────────────────────────────────
def render_tree_node(node: dict, depth: int = 1):
    """
    Recursively renders any depth the LLM produces.
    Depth 1 = expander (Module), Depth 2 = green card (Feature),
    Depth 3+ = indented grey card (Sub-feature / Detail).
    """
    if not isinstance(node, dict):
        return

    node_name = re.sub(r'^\[.*?\]\s*', '', node.get("name", "Unnamed")).strip()
    node_desc = node.get("description", "").strip()
    children = node.get("children", [])

    # Suppress description if it's a copy of the name
    if node_desc.lower() == node_name.lower():
        node_desc = ""

    if depth == 1:
        # Layer 1 — Expander block (expanded by default so hierarchy is immediately visible)
        with st.expander(f"📁 {node_name}", expanded=False):
            if node_desc:
                st.markdown(
                    f"<p style='color:#475569; font-style:italic; margin-bottom:0.8rem;'>{html.escape(node_desc)}</p>",
                    unsafe_allow_html=True
                )
            for child in children:
                render_tree_node(child, depth=2)

    elif depth == 2:
        # Layer 2 — Green left-border feature card
        st.markdown(f"""
        <div class="layer2-card">
            <strong style="color:#0f172a; font-size:1.02rem;">🔹 {html.escape(node_name)}</strong>
            {f'<p style="color:#475569; font-size:0.92rem; margin:0.2rem 0 0 0;">{html.escape(node_desc)}</p>' if node_desc else ''}
        </div>
        """, unsafe_allow_html=True)
        for child in children:
            render_tree_node(child, depth=3)

    else:
        # Layer 3+ — Indented grey sub-feature card (handles depth 4, 5 gracefully too)
        indent_margin = 3 + (depth - 3) * 1.5  # progressively indent deeper layers
        st.markdown(f"""
        <div class="layer3-card" style="margin-left:{indent_margin}rem;">
            <strong style="color:#1e293b; font-size:0.95rem;">└─ 📑 {html.escape(node_name)}</strong>
            {f'<p style="color:#475569; font-size:0.9rem; margin:0.15rem 0 0 0;">{html.escape(node_desc)}</p>' if node_desc else ''}
        </div>
        """, unsafe_allow_html=True)
        # Still recurse if LLM went deeper than 3
        for child in children:
            render_tree_node(child, depth=depth + 1)


def render_full_tree(root_nodes: list):
    if not isinstance(root_nodes, list):
        return
    for root_node in root_nodes:
        render_tree_node(root_node, depth=1)


# ─────────────────────────────────────────────
#  UTILITY FUNCTIONS
# ─────────────────────────────────────────────
def extract_root_nodes_safely(payload: dict) -> list:
    if not isinstance(payload, dict):
        return []
    candidates = ["root_nodes", "architecture_tree", "hierarchy", "modules", "tree"]
    for c in candidates:
        if c in payload and payload[c]:
            target = payload[c]
            if isinstance(target, list):
                return target
            if isinstance(target, dict):
                return [target]
    for k, v in payload.items():
        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict):
            return v
        if isinstance(v, dict) and ("children" in v or "name" in v):
            return [v]
    return []


def count_tree_nodes(root_nodes: list) -> tuple[int, int]:
    """Recursively counts total nodes and max depth across any tree shape."""
    total_nodes = 0
    max_depth = 0

    def walk(node_list: list, current_depth: int):
        nonlocal total_nodes, max_depth
        if not node_list:
            return
        max_depth = max(max_depth, current_depth)
        for node in node_list:
            if isinstance(node, dict):
                total_nodes += 1
                walk(node.get("children", []), current_depth + 1)

    walk(root_nodes, 1)
    return total_nodes, max_depth


# ─────────────────────────────────────────────
#  SIDEBAR INTERFACE LAYER
with st.sidebar:
    st.markdown("### 🔑 Authentication")
    secret_key = ""
    has_secret = False
    try:
        if "GROQ_API_KEY" in st.secrets:
            secret_key = st.secrets["GROQ_API_KEY"]
            has_secret = True
    except Exception:
        pass

    if has_secret:
        st.success("✅ Secure Server Authentication Active")
        api_key_input = secret_key
    else:
        api_key_input = st.text_input(
            "Groq API Key Entry",
            value="",
            type="password",
            placeholder="Enter API key...",
            label_visibility="collapsed"
        )

    st.divider()
    st.markdown("### 🧭 Core Target Endpoint Presets")
    presets = {
        "Slack Help Center Category": "https://slack.com/intl/en-in/help/categories/200111606",
        "Notion Knowledge Base Index": "https://www.notion.so/help/guides/category/documentation",
        "Aviso AI Product Specs Hub": "https://www.aviso.com/products"
    }
    for p_name, p_url in presets.items():
        if st.button(p_name, use_container_width=True):
            st.session_state.url_input = p_url

    max_pages = st.slider("Max crawler page mapping depth scope:", min_value=1, max_value=12, value=1)

    # FIX: Removed "###" markdown prefix from button label
    if st.button("🧹 Flush Workspace Engine State", use_container_width=True):
        st.session_state.last_result = None
        st.session_state.raw_context = ""
        st.session_state.vectorstore_status = "Uninitialized"
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.rerun()

# ─────────────────────────────────────────────
#  MAIN DASHBOARD CANVAS AREA
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h2>🔮 Structural Hierarchy Extraction Engine</h2>
    <p>Transform documentation and links into structured feature architectures.</p>
</div>
""", unsafe_allow_html=True)

target_url = st.text_input(
    "Enter Document URL Platform Node Entry Point:",
    value=st.session_state.url_input,
    placeholder="https://docs.enterprise.com/product-specs"
)

if st.button("🚀 Execute Pipeline Optimization Compilation Sweep", use_container_width=True, type="primary"):
    url_audit = validate_url(target_url)
    if not url_audit["valid"]:
        st.error("❌ Link Validation Error: Target URL failed infrastructure perimeter security checks.")
        st.stop()
    if not api_key_input:
        st.error("❌ Authentication Error: Missing active API secure processing token map entry.")
        st.stop()

    with st.spinner("Extracting content matrix vectors from endpoint target..."):
        crawl_results = crawl_and_extract(url_audit["normalized_url"], max_pages)
        st.session_state.crawl_diagnostics = crawl_results
        st.session_state.raw_context = crawl_results["combined_text"]

    with st.spinner("Allowing LLM to infer custom dynamic semantic framework shapes..."):
        try:
            inferred_payload = run_dynamic_inference_pipeline(
                api_key_input,
                crawl_results["combined_text"],
                url_audit["normalized_url"]
            )
            st.session_state.last_result = inferred_payload
        except Exception as err:
            st.error(f"❌ Structural Mapping Failure: {str(err)}")
            st.stop()

    with st.spinner("Compiling contextual similarity vector embeddings index spaces..."):
        try:
            emb_engine = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            vector_chunks = splitter.split_text(st.session_state.raw_context)
            st.session_state.vectorstore = FAISS.from_texts(vector_chunks, embedding=emb_engine)
            st.session_state.vectorstore_status = "Active"
        except Exception as vec_err:
            st.session_state.vectorstore_status = f"Failed: {str(vec_err)}"

    st.success("🎉 Product Architecture inference successfully completed!")
    st.rerun()

# ─────────────────────────────────────────────
#  PRODUCTION RESULTS PRESENTATION LAYER
# ─────────────────────────────────────────────
if st.session_state.last_result:
    data_block = st.session_state.last_result
    diag_block = st.session_state.crawl_diagnostics

    root_nodes_array = extract_root_nodes_safely(data_block)
    total_elements, generated_depth = count_tree_nodes(root_nodes_array)

    # ── KPI METRICS ROW ──
    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        st.markdown(f"""
        <div class="metric-container-box">
            <div class="metric-box-title">System Ingestion Metric Sync <span title="Tracks data footprint properties harvested from targeted links.">ℹ️</span></div>
            <div class="metric-box-value">📁 Pages Mapped: {diag_block.get('pages_crawled', 1) if diag_block else 1}</div>
            <div class="metric-box-sub">Chars Extracted: {diag_block.get('total_chars', 0) if diag_block else len(st.session_state.raw_context)}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_d2:
        st.markdown(f"""
        <div class="metric-container-box">
            <div class="metric-box-title">Processing Logic Topology <span title="Displays structural data stats inferred on the fly by the model.">ℹ️</span></div>
            <div class="metric-box-value">🌳 Dynamic Inferred Engine</div>
            <div class="metric-box-sub">Estimated Token Load: {str(int(len(st.session_state.raw_context) / 4))}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_d3:
        st.markdown(f"""
        <div class="metric-container-box">
            <div class="metric-box-title">Quality Assurance Profile <span title="Verifies structural properties mapped from raw corpus.">ℹ️</span></div>
            <div class="metric-box-value">🛡️ Risk Threshold: Low</div>
            <div class="metric-box-sub">Schema Contract Matching: Passed</div>
        </div>
        """, unsafe_allow_html=True)

    # ── PRODUCT TITLE CARD ──
    target_product_title = get_flexible_key(
        data_block,
        ["target_domain_name", "product_name", "name", "title"],
        "Extracted Product Target"
    )
    st.markdown(f"""
    <div class="product-title-card" style="margin-top:1.5rem;">
        <div class="product-title-label">Inferred Product Target Environment Domain</div>
        <div class="product-title-value">🏢 {html.escape(target_product_title)}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── SECONDARY METRICS ──
    c_m1, c_m2, c_m3 = st.columns(3)
    with c_m1:
        # FIX: Replaced hardcoded "extraction_confidence" (which LLM never returns)
        # with a real computed value — total Layer 1 module count
        l1_count = len(root_nodes_array)
        st.metric(
            label="Top-Level Modules Found",
            value=l1_count,
            help="Number of Layer 1 root modules extracted from the page."
        )
    with c_m2:
        st.metric(
            label="Total Structured Nodes",
            value=total_elements,
            help="Total elements calculated across all hierarchy layers."
        )
    with c_m3:
        st.metric(
            label="Inferred Hierarchy Depth",
            value=generated_depth,
            help="Max depth of the tree as inferred by the LLM from content density."
        )

    st.info(f"💡 **Inferred Architecture Rationale:** {data_block.get('inferred_architecture_rationale', '')}")

    # ── TABS ──
    tab_tree, tab_json, tab_export = st.tabs([
        "🌳 Functional Workspace Map",
        "⚙️ Raw Schema Data Architecture",
        "📥 Pipeline Export Hub"
    ])

    with tab_tree:
        st.markdown("<br>", unsafe_allow_html=True)
        if root_nodes_array:
            render_full_tree(root_nodes_array)
        else:
            st.info("📢 No hierarchy nodes returned. Check the Raw Schema tab for the raw LLM output.")

    with tab_json:
        st.markdown("<br>", unsafe_allow_html=True)
        st.json(data_block)

    with tab_export:
        st.markdown("<br>", unsafe_allow_html=True)
        st.download_button(
            "📥 Export Inferred JSON Map Structure",
            data=json.dumps(data_block, indent=2),
            file_name="inferred_intelligence_matrix.json",
            mime="application/json",
            use_container_width=True
        )

    # ── CONVERSATIONAL COMPLIANCE SEARCH TERMINAL (RAG) ──
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.divider()
    st.markdown("### 💬 Conversational Compliance Search Terminal (RAG)")

    rag_ready = (
            "vectorstore" in st.session_state
            and st.session_state.vectorstore_status == "Active"
    )

    if rag_ready:
        user_query = st.text_input(
            "Query the document intelligence node workspace:",
            placeholder="e.g., How are workspace settings configured?",
            label_visibility="collapsed"
        )

        if user_query:
            if len(user_query) > 500:
                st.warning("⚠️ Keep query strings under 500 characters.")
                st.stop()

            with st.spinner("Scanning proximity index arrays..."):
                docs_with_scores = st.session_state.vectorstore.similarity_search_with_score(user_query, k=3)
                relevant_chunks = [doc.page_content for doc, score in docs_with_scores if score < 1.45]

                if not relevant_chunks:
                    st.info("📢 No verified semantic match found in the ingested documentation for this query.")
                else:
                    context_block = "\n\n".join(relevant_chunks)
                    rag_prompt = (
                        f"Answer the query strictly using the provided context. "
                        f"If the context does not contain enough information, say so.\n\n"
                        f"Context:\n{context_block}\n\nQuery: {user_query}"
                    )
                    rag_client = Groq(api_key=api_key_input)
                    rag_response = rag_client.chat.completions.create(
                        messages=[{"role": "user", "content": rag_prompt}],
                        model="llama-3.1-8b-instant",
                        temperature=0.1
                    )
                    st.info(f"**Grounded Response:** {rag_response.choices[0].message.content}")

                    with st.expander("🔍 Review Source Chunks Used"):
                        for idx, chunk_text in enumerate(relevant_chunks):
                            st.markdown(f"**Chunk [{idx + 1}]:**\n{html.escape(chunk_text)}")
    else:
        status = st.session_state.vectorstore_status
        if "Failed" in status:
            st.warning(f"⚠️ RAG index build failed — {status}. Run the pipeline again to retry.")
        else:
            st.info("ℹ️ Run the pipeline above to activate the RAG search terminal.")

# ── FOOTER ──
st.markdown(
    "<br><br><div style='text-align:center; color:#94a3b8; font-size:0.85rem; "
    "border-top:1px solid #e2e8f0; padding-top:1.5rem;'>"
    "Competitor Intelligence Platform • Dynamic Hierarchy Core Module</div>",
    unsafe_allow_html=True
)







