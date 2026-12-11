"""
DRHP / RHP Q&A chatbot: free stack
Parse (PyMuPDF) -> chunk -> embed (BGE, local) -> Chroma (local) -> Gemini (free tier) -> Streamlit

Run:  streamlit run app.py
"""
import sys

# Streamlit Cloud (Linux) can ship an old sqlite3 that ChromaDB rejects; use the bundled one if present.
try:
    import pysqlite3  # noqa: F401
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

import chromadb
import pymupdf  # PyMuPDF
import streamlit as st
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ---------- Config ----------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")  # if this is retired later, check the current name in AI Studio
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # swap to "BAAI/bge-m3" for better quality (slower, bigger)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
PER_QUERY_K = 10  # candidates per search query
FINAL_K = 12  # chunks finally sent to the LLM
DB_PATH = "./chroma_db"
DOCS_DIR = os.getenv("DOCS_DIR", "./documents")  # put your DRHP / RHP PDFs in this folder
STATUS_PATH = "./index_status.json"  # remembers which files in the folder are already indexed

ASSETS = Path(__file__).parent / "assets"
try:
    from PIL import Image
    _icon = Image.open(ASSETS / "favicon.png")
except Exception:
    _icon = "📄"

st.set_page_config(page_title="DRHP / RHP Chatbot", page_icon=_icon, layout="wide")

# Brand: Vridhi Wealth (deep green + gold). Base colours live in .streamlit/config.toml.
LOGO_PATH = ASSETS / "logo.png"
LOGO_WIDTH = 280  # logo width in pixels (make it bigger or smaller here)

st.markdown("""
<style>
:root { --brand-green: #0B6148; --brand-gold: #C39A49; }
h1, h2, h3 { color: var(--brand-green) !important; }
h1 { border-bottom: 3px solid var(--brand-gold); padding-bottom: 0.4rem; }
[data-testid="stSidebar"] { border-right: 2px solid var(--brand-gold); }
.stButton > button:hover { border-color: var(--brand-gold); color: var(--brand-green); }
div[data-baseweb="select"] > div { border-color: var(--brand-gold); }
</style>
""", unsafe_allow_html=True)


# ---------- Cached resources ----------
@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def get_embedder():
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource
def get_chroma():
    return chromadb.PersistentClient(path=DB_PATH)


def get_llm():
    key = st.session_state.get("api_key") or os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)


# ---------- Ingestion ----------
def split_text(text, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def table_to_text(rows):
    lines = []
    for row in rows:
        cells = [(c or "").replace("\n", " ").strip() for c in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def parse_pdf(pdf_bytes):
    """Returns (chunks, metadatas, scanned_pages). Each chunk keeps its page number."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    chunks, metas, scanned = [], [], 0
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text") or ""
        if len(text.strip()) < 50:
            scanned += 1  # likely an image-only page (needs OCR, not handled here)
        for c in split_text(text):
            chunks.append(c)
            metas.append({"page": i, "type": "text"})
        # Tables are kept whole as their own chunk so numbers stay together
        try:
            for t in page.find_tables().tables:
                tt = table_to_text(t.extract())
                if len(tt) > 40:
                    chunks.append(f"TABLE (page {i}):\n{tt[:6000]}")
                    metas.append({"page": i, "type": "table"})
        except Exception:
            pass
    return chunks, metas, scanned


def ingest(pdf_bytes, collection_name):
    client = get_chroma()
    col = client.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})
    if col.count() > 0:
        return col, None, 0  # already indexed
    chunks, metas, scanned = parse_pdf(pdf_bytes)
    emb = get_embedder().encode(chunks, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    ids = [f"c{i}" for i in range(len(chunks))]
    for s in range(0, len(chunks), 500):  # add in batches
        col.add(
            ids=ids[s:s + 500],
            documents=chunks[s:s + 500],
            embeddings=emb[s:s + 500].tolist(),
            metadatas=metas[s:s + 500],
        )
    return col, len(chunks), scanned


# ---------- Q&A ----------
def rewrite_question(llm, history, question):
    """Turn a follow-up like 'what about promoters?' into a standalone question."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:])
    prompt = (
        "Rewrite the last question as a standalone question using the conversation for context. "
        "Return only the rewritten question.\n\n"
        f"Conversation:\n{convo}\n\nLast question: {question}"
    )
    try:
        return llm.models.generate_content(model=GEMINI_MODEL, contents=prompt).text.strip()
    except Exception:
        return question


def expand_queries(llm, question):
    """Ask the LLM for alternative searches using the document's own terminology."""
    prompt = (
        "You are searching an Indian IPO offer document (DRHP/RHP). Write 4 short alternative search "
        "queries for the question below, using the document's own terminology where relevant "
        "(e.g. 'Offer for Sale', 'Selling Shareholders', 'Fresh Issue', 'Objects of the Offer', "
        "'Promoter Group', 'Book Running Lead Managers', 'Basis for Offer Price'). "
        "One query per line, no numbering, no extra text.\n\nQuestion: " + question
    )
    try:
        text = llm.models.generate_content(model=GEMINI_MODEL, contents=prompt).text
        extra = [l.strip("-* \t") for l in text.splitlines() if l.strip()][:4]
    except Exception:
        extra = []
    return [question] + extra


def get_bm25(col):
    cache = st.session_state.setdefault("bm25", {})
    if col.name not in cache:
        data = col.get(include=["documents", "metadatas"])
        tokens = [re.findall(r"\w+", d.lower()) for d in data["documents"]]
        cache[col.name] = (BM25Okapi(tokens), data["documents"], data["metadatas"])
    return cache[col.name]


def retrieve(llm, col, question):
    """Hybrid search: vector + keyword (BM25), over several query phrasings, merged with rank fusion."""
    queries = expand_queries(llm, question)
    embedder = get_embedder()
    bm25, docs, metas = get_bm25(col)
    fused = {}

    def add(pairs):
        for rank, (d, m) in enumerate(pairs):
            key = (m["page"], m["type"], d[:120])
            entry = fused.setdefault(key, [0.0, d, m])
            entry[0] += 1.0 / (60 + rank)

    for q in queries:
        qe = embedder.encode([QUERY_PREFIX + q], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=qe, n_results=PER_QUERY_K)
        add(list(zip(res["documents"][0], res["metadatas"][0])))
        scores = bm25.get_scores(re.findall(r"\w+", q.lower()))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:PER_QUERY_K]
        add([(docs[i], metas[i]) for i in top])

    ranked = sorted(fused.values(), key=lambda x: x[0], reverse=True)[:FINAL_K]
    return [(d, m) for _, d, m in ranked]


def answer(llm, question, hits):
    context = "\n\n---\n\n".join(f"[Page {m['page']}]\n{d}" for d, m in hits)
    prompt = f"""You are an assistant that answers questions about an Indian IPO offer document (DRHP/RHP).
Rules:
- Use ONLY the context below. If the answer is not there, say "I couldn't find this in the retrieved parts of the document."
- Quote numbers exactly as written, with units (₹ million, ₹ crore, etc.).
- Cite page numbers like (p. 123) after each claim.
- If context looks like a partially extracted table, say so rather than guessing.
- Terminology: 'Offer for Sale' / 'Selling Shareholders' means existing shareholders or promoters are selling shares; 'Fresh Issue' means the company is issuing new shares. 'Offer' = Fresh Issue + Offer for Sale.

Context:
{context}

Question: {question}
Answer:"""
    return llm.models.generate_content(model=GEMINI_MODEL, contents=prompt).text


# ---------- Folder-based library ----------
def load_status():
    if os.path.exists(STATUS_PATH):
        try:
            with open(STATUS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_status(status):
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)


def scan_folder():
    """{file name: (size, modified time)} for every PDF currently in the documents folder."""
    os.makedirs(DOCS_DIR, exist_ok=True)
    found = {}
    for e in os.scandir(DOCS_DIR):
        if e.is_file() and e.name.lower().endswith(".pdf") and not e.name.startswith((".", "~$")):
            stt = e.stat()
            found[e.name] = (stt.st_size, int(stt.st_mtime))
    return found


def drop_index(doc_id, status):
    """Delete an index, unless another file in the folder still uses it."""
    if not doc_id or any(e.get("doc_id") == doc_id for e in status.values()):
        return
    try:
        get_chroma().delete_collection(doc_id)
    except Exception:
        pass
    st.session_state.get("bm25", {}).pop(doc_id, None)


def sync_with_folder():
    """Make the app match the folder: removed or changed files lose their old index."""
    files = scan_folder()
    status = load_status()
    changed = False
    for name in list(status):
        entry = status[name]
        gone = name not in files
        modified = (not gone) and (entry.get("size"), entry.get("mtime")) != files[name]
        if gone or modified:
            status.pop(name)
            drop_index(entry.get("doc_id"), status)
            st.session_state.get("chats", {}).pop(name, None)
            changed = True
    if changed:
        save_status(status)
    return files, status


def index_file(name, status):
    path = os.path.join(DOCS_DIR, name)
    with open(path, "rb") as f:
        data = f.read()
    doc_id = "doc_" + hashlib.sha256(data).hexdigest()[:24]
    col_, n_chunks, scanned = ingest(data, doc_id)  # instant if this exact file was indexed before
    stt = os.stat(path)
    status[name] = {
        "doc_id": doc_id,
        "size": stt.st_size,
        "mtime": int(stt.st_mtime),
        "chunks": n_chunks or col_.count(),
        "scanned_pages": scanned,
        "indexed_at": datetime.now().strftime("%d %b %Y, %H:%M"),
    }
    save_status(status)


# ---------- UI ----------
st.title("DRHP / RHP Chatbot")

for key, default in [("active_doc", None), ("chats", {})]:
    st.session_state.setdefault(key, default)

files, status = sync_with_folder()
names = sorted(files, key=str.lower)
if st.session_state.active_doc not in names:
    st.session_state.active_doc = None

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=LOGO_WIDTH)
    st.header("Setup")
    st.text_input("Gemini API key", type="password", key="api_key",
                  help="Free key from Google AI Studio. Or set the GEMINI_API_KEY environment variable.")

    st.subheader(f"Documents ({len(names)})")
    st.caption(f"Folder: {os.path.abspath(DOCS_DIR)}")
    if st.button("🔄 Refresh list", use_container_width=True):
        st.rerun()
    if not names:
        st.caption("No PDFs found. Copy DRHP / RHP PDFs into the folder above, then click Refresh.")
    if names:
        st.selectbox(
            "Select a document",
            options=names,
            index=None,
            placeholder="Choose a document...",
            key="active_doc",
            format_func=lambda n: f"{'📄' if status.get(n, {}).get('doc_id') else '⏳'} {n}",
        )
        st.caption("📄 ready · ⏳ will be indexed the first time you open it")
    st.caption("To remove a document, delete the file from the folder.")

active = st.session_state.get("active_doc")

if not active:
    st.info("Select a document in the sidebar. To add one, copy the PDF into the documents folder and click Refresh.")
    st.stop()

st.subheader(active)

entry = status.get(active)
if not entry or not entry.get("doc_id"):
    with st.spinner("Reading and indexing the document (a few minutes for large files, only done once)..."):
        index_file(active, status)
    st.rerun()  # refresh the sidebar icons

if entry.get("scanned_pages"):
    st.warning(f"{entry['scanned_pages']} page(s) had little or no extractable text (likely scanned images) "
               "and are not searchable in this version.")

col = get_chroma().get_collection(entry["doc_id"])

llm = get_llm()
if llm is None:
    st.warning("Add your Gemini API key in the sidebar to ask questions.")
    st.stop()

messages = st.session_state.chats.setdefault(active, [])

for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if q := st.chat_input("Ask about the document (e.g. 'What is the fresh issue size?')"):
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            standalone = rewrite_question(llm, messages, q)
            hits = retrieve(llm, col, standalone)
            try:
                reply = answer(llm, standalone, hits)
            except Exception as e:
                reply = f"Error calling Gemini (rate limit or bad key?): {e}"
        st.markdown(reply)
        with st.expander("Sources used"):
            for d, m in hits:
                st.markdown(f"**Page {m['page']}** ({m['type']})")
                st.text(d[:600] + ("..." if len(d) > 600 else ""))
    messages += [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]
