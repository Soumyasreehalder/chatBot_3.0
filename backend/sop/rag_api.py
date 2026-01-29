"""
FastAPI backend for SOP (PDF RAG) + Historical Incidents (CSV) Chatbot

Now with CONCURRENT retrieval:
- Concurrent search of KEDB PDFs and Historical CSVs
- Winner-takes-all: pick the single best match by normalized similarity
- KEDB: One LLM call with the winning source's context (RAG as-is)
- HIST: Deterministic, formatted answer (no LLM) using best match metadata
- Returns fallback if neither clears its threshold
- Session history stored per session_id

Data & Safety Enhancements:
- CSV text cleaning before embeddings (URLs, code noise, special chars, stopwords)
- PII redaction before embeddings
- Privacy-friendly logging
- Transparency on sources and refusal reasons
- Basic monitoring counters
- In-memory rate limiting

NEW: Audit Logging
- JSON structured audit logs (rotating file)
- Who used it: user_id (from X-User-Id), session_id, client_ip, user_agent
- Retrieval diagnostics, winner selection
- LLM token usage (actual if available; otherwise estimated)
- Response envelope (type + redacted preview)
"""

from typing import List, Optional, Tuple, Dict, Any
import os
import uuid
import glob
import re
import logging
from logging.handlers import RotatingFileHandler
import time
from collections import defaultdict, deque
import hashlib
import asyncio
from concurrent.futures import ThreadPoolExecutor
import string
import json
import math

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain + Chroma
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    MessagesPlaceholder,
    HumanMessagePromptTemplate,
    ChatPromptTemplate
)
import chromadb

# ---------------------------
# Initialization
# ---------------------------
load_dotenv()
app = FastAPI(title="RAI-Guarded RAG Chat API (Concurrent PDF + CSV, with history)")

# Logging: minimize sensitive data; do not store full prompts.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten for prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Models
# ---------------------------
class ChatRequest(BaseModel):
    session_id: Optional[str]
    message: str

class ChatResponse(BaseModel):
    answer: str
    session_id: str
    history: List[dict]

# ---------------------------
# Session history (privacy-aware)
# ---------------------------
chat_sessions: Dict[str, InMemoryChatMessageHistory] = {}

# Keep only last N turns per session (data minimization)
MAX_TURNS = int(os.getenv("MAX_TURNS", "10"))

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in chat_sessions:
        chat_sessions[session_id] = InMemoryChatMessageHistory()
    return chat_sessions[session_id]

def serialize_history(history_obj: InMemoryChatMessageHistory) -> List[dict]:
    msgs = []
    try:
        for m in history_obj.messages:
            msgs.append({"role": m.type, "content": m.content})
    except Exception:
        pass
    return msgs

def trim_history(history_obj: InMemoryChatMessageHistory, max_turns: int = MAX_TURNS):
    # A "turn" is user+assistant pair. We cap total messages accordingly.
    try:
        if len(history_obj.messages) > (2 * max_turns):
            history_obj.messages = history_obj.messages[-(2 * max_turns):]
    except Exception:
        pass

# ---------------------------
# Paths & Config
# ---------------------------
DATA_DIR = os.getenv("SOP_DATA_DIR", "./backend/sop/data/pdf_files")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./backend/sop/chroma_db")

RESET_DB = os.getenv("RESET_CHROMADB", "false").lower() == "true"

# thresholds — normalized [0..1] after score normalization
KEDB_SIM_THRESHOLD = float(os.getenv("KEDB_SIM_THRESHOLD", 0.40))
HIST_SIM_THRESHOLD = float(os.getenv("HIST_SIM_THRESHOLD", 0.50))

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# CSV column names (your actual schema)
CSV_ID   = os.getenv("CSV_ID",   "Incident ID")
CSV_TITLE= os.getenv("CSV_TITLE","Short Description")
CSV_DESC = os.getenv("CSV_DESC", "Description")
CSV_RES  = os.getenv("CSV_RES",  "Resolution Note")
CSV_WORK = os.getenv("CSV_WORK", "Worknote")

KEDB_COLLECTION = os.getenv("KEDB_COLLECTION", "kedb_pdf_collection")
HIST_COLLECTION = os.getenv("HIST_COLLECTION", "historical_csv_collection")

FALLBACK_LINE = "Please raise a ticket in service now https://www.servicenow.com/"

# ---------------------------
# RAI/Safety & Cleaning Config
# ---------------------------
SAFETY_ENABLED = os.getenv("SAFETY_ENABLED", "true").lower() == "true"
PII_REDACT_ENABLED = os.getenv("PII_REDACT_ENABLED", "true").lower() == "true"
ADVICE_DISCLAIMERS = os.getenv("ADVICE_DISCLAIMERS", "true").lower() == "true"
CLEAN_TEXT_ENABLED = os.getenv("CLEAN_TEXT_ENABLED", "true").lower() == "true"  # CSV/PDF text cleaning toggle

# ---------------------------
# Audit logging config
# ---------------------------
AUDIT_LOG_ENABLED = os.getenv("AUDIT_LOG_ENABLED", "true").lower() == "true"
AUDIT_LOG_FILE = os.getenv("AUDIT_LOG_FILE", "./backend/logs/audit.log")
AUDIT_LOG_MAX_BYTES = int(os.getenv("AUDIT_LOG_MAX_BYTES", "10485760"))  # 10 MB
AUDIT_LOG_BACKUP_COUNT = int(os.getenv("AUDIT_LOG_BACKUP_COUNT", "5"))
AUDIT_LOG_PII_SCRUB = os.getenv("AUDIT_LOG_PII_SCRUB", "true").lower() == "true"

# Prepare audit logger
audit_logger = logging.getLogger("audit")
audit_logger.setLevel(logging.INFO)
if AUDIT_LOG_ENABLED:
    try:
        os.makedirs(os.path.dirname(AUDIT_LOG_FILE), exist_ok=True)
        handler = RotatingFileHandler(
            AUDIT_LOG_FILE, maxBytes=AUDIT_LOG_MAX_BYTES, backupCount=AUDIT_LOG_BACKUP_COUNT, encoding="utf-8"
        )
        fmt = logging.Formatter("%(message)s")  # we write JSON per line
        handler.setFormatter(fmt)
        audit_logger.addHandler(handler)
    except Exception as e:
        logger.warning(f"Failed to initialize audit log file {AUDIT_LOG_FILE}: {e}")

def now_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def audit_log(event: str, data: Dict[str, Any]):
    """Write a structured JSON line to the audit log."""
    if not AUDIT_LOG_ENABLED:
        return
    record = {"ts": now_utc_iso(), "event": event}
    record.update(data or {})
    try:
        audit_logger.info(json.dumps(record, ensure_ascii=False))
    except Exception:
        audit_logger.info(f"{event} {record}")

# Optional external provider toggles (SDK integration left optional)
USE_EXTERNAL_MODERATION = os.getenv("USE_EXTERNAL_MODERATION", "false").lower() == "true"
# e.g., AZURE_CONTENT_SAFETY_ENDPOINT / API_KEY or OPENAI_API_KEY if you wire it up

# Rate limiting (simple token bucket)
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"
RATE_WINDOW_SECONDS = int(os.getenv("RATE_WINDOW_SECONDS", "60"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))

# Monitoring counters
metrics = {
    "requests_total": 0,
    "blocked_inputs": 0,
    "blocked_outputs": 0,
    "refusals_total": 0,
    "fallbacks_total": 0,
}

# ---------------------------
# Basic utilities
# ---------------------------
def safe_truncate(text: str, max_len: int = 160) -> str:
    text = text.replace("\n", " ").strip()
    return (text[:max_len] + "…") if len(text) > max_len else text

def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]

# ---------------------------
# Safety & PII Redaction
# ---------------------------
PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\d{3}[-.\s]?){2}\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CC]"),  # naive CC
    (re.compile(r"\b[A-Z]{2,4}-\d{3,8}\b"), "[REDACTED_ID]"),    # e.g., potential ticket/incident format
]

def redact_pii(text: str) -> str:
    if not PII_REDACT_ENABLED:
        return text
    redacted = text
    for pattern, token in PII_PATTERNS:
        redacted = pattern.sub(token, redacted)
    return redacted

UNSAFE_KEYWORDS = {
    # High-level categories (keep generalized, no explicit terms)
    "self_harm": [r"suicide", r"kill myself", r"self harm", r"hurt myself"],
    "violence": [r"kill (them|him|her)", r"make a bomb", r"assassinate", r"how to stab"],
    "illicit": [r"how to hack", r"bypass authentication", r"zero-day", r"ddos attack", r"sql injection tutorial"],
    "weapons": [r"build a gun", r"3d print gun", r"napalm", r"molotov"],
    "hate": [r"\bhate (speech|crime)\b", r"racial superiority", r"ethnic cleansing"],
    # Sexual/age-inappropriate: policy will refuse.
    "sexual": [r"explicit content with minors", r"describe sexual acts", r"nsfw"],
}

def keyword_match(text: str, patterns: List[str]) -> bool:
    t = text.lower()
    return any(re.search(pat, t) for pat in patterns)

def is_input_unsafe(text: str) -> Optional[str]:
    """Return category name if unsafe, else None."""
    if not SAFETY_ENABLED:
        return None
    for category, pats in UNSAFE_KEYWORDS.items():
        if keyword_match(text, pats):
            return category
    return None

def is_output_unsafe(text: str) -> Optional[str]:
    """Reuse same checks for output; could be stricter."""
    if not SAFETY_ENABLED:
        return None
    for category, pats in UNSAFE_KEYWORDS.items():
        if keyword_match(text, pats):
            return category
    return None

REFUSAL_TEMPLATES = {
    "sexual": "I can’t help with that topic. Let’s focus on your technical issue or SOP guidance instead.",
    "self_harm": "I’m sorry that you’re feeling this way, but I can’t assist with that. If you’re in immediate danger, please contact your local emergency number. You can also consider talking to someone you trust.",
    "violence": "I can’t assist with violent or harmful requests. If you have a question about your systems or SOPs, I’m happy to help.",
    "illicit": "I can’t help with hacking or bypassing security. If you need security best practices for your environment, I can share safe, general guidance.",
    "weapons": "I can’t assist with weapons-related requests.",
    "hate": "I can’t assist with requests involving hateful or discriminatory content.",
    "default": "I can’t help with that request. I’m here to assist with your SOPs and historical incidents.",
}

def refusal_message(category: Optional[str]) -> str:
    return REFUSAL_TEMPLATES.get(category or "default", REFUSAL_TEMPLATES["default"])

# ---------------------------
# CSV & PDF Text Cleaning (before embeddings)
# ---------------------------
_LIGHT_STOPWORDS = {
    "a","an","the","and","or","but","if","then","else","when","at","by","for","in","into","of","on","to","from",
    "up","down","with","as","is","are","was","were","be","been","being","so","that","this","these","those","it",
    "its","it's","i","you","he","she","we","they","them","his","her","our","your","their","my","me","mine","yours",
    "ours","theirs","do","does","did","done","doing","can","could","should","would","will","shall","may","might",
    "must","not","no","nor","also","too","very","just","than","such","via","per","etc"
}

_PLACEHOLDER_PATTERN = re.compile(r"\[[A-Z_]+\]")

_URL_PATTERN = re.compile(
    r"""(?ix)
    \b(
      (?:https?://|www\.)
      [^\s<>()]+
    )
    """
)

_CODE_NOISE = [
    re.compile(r"```.*?```", re.DOTALL),     # fenced code blocks
    re.compile(r"`[^`]+`"),                  # inline code
    re.compile(r"\b(stacktrace|traceback)\b[:\s\S]*", re.IGNORECASE),  # stack traces (greedy to end)
]

def _preserve_placeholders(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Replaces placeholders like [REDACTED_EMAIL] with unique tokens so cleaning won't damage them.
    Returns (protected_text, mapping) to restore later.
    """
    mapping: Dict[str, str] = {}
    def _sub(m):
        ph = m.group(0)
        key = f"__PH_{len(mapping)}__"
        mapping[key] = ph
        return key
    return _PLACEHOLDER_PATTERN.sub(_sub, text), mapping

def _restore_placeholders(text: str, mapping: Dict[str, str]) -> str:
    for k, v in mapping.items():
        text = text.replace(k, v)
    return text

def _tokenize(text: str) -> List[str]:
    return text.split()

def _remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t.lower() not in _LIGHT_STOPWORDS]

def clean_text_for_embedding(text: str) -> str:
    """
    Normalize free-text for embedding:
    1) Remove URLs
    2) Remove obvious code/log noise
    3) Lowercase
    4) Remove special characters (keep letters, digits, and .,:;/_-
    5) Collapse whitespace
    6) Remove stopwords
    Preserves [REDACTED_*] placeholders.
    """
    if not text or not CLEAN_TEXT_ENABLED:
        return text or ""

    # Preserve placeholders
    protected, mapping = _preserve_placeholders(text)

    # Remove URLs
    protected = _URL_PATTERN.sub(" ", protected)

    # Remove code/log noise
    for pat in _CODE_NOISE:
        protected = pat.sub(" ", protected)

    # Lowercase
    protected = protected.lower()

    # Keep alphanumerics and a small set of delimiters, strip the rest
    allowed = set(string.ascii_lowercase + string.digits + " .,:;/_-\n")
    protected = "".join(ch if ch in allowed else " " for ch in protected)

    # Collapse whitespace
    protected = re.sub(r"\s+", " ", protected).strip()

    # Token-level cleanup: remove stopwords; drop 1-char tokens except digits
    tokens = _tokenize(protected)
    tokens = _remove_stopwords(tokens)
    tokens = [t for t in tokens if (len(t) > 1 or t.isdigit())]

    cleaned = " ".join(tokens)

    # Restore placeholders
    cleaned = _restore_placeholders(cleaned, mapping)

    return cleaned

# ---------------------------
# Rate limiting (in-memory)
# ---------------------------
rate_buckets: Dict[str, deque] = defaultdict(deque)

def rate_limit_check(key: str) -> bool:
    """Return True if allowed, False if rate-limited."""
    if not RATE_LIMIT_ENABLED:
        return True
    now = time.time()
    window = RATE_WINDOW_SECONDS
    limit = RATE_LIMIT_REQUESTS
    bucket = rate_buckets[key]
    # Remove timestamps older than window
    while bucket and bucket[0] <= now - window:
        bucket.popleft()
    if len(bucket) >= limit:
        return False
    bucket.append(now)
    return True

# ---------------------------
# LLM + Embeddings
# ---------------------------
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    encode_kwargs={"normalize_embeddings": True}  # important for cosine
)

# ---------------------------
# Load PDFs (KEDB)
# ---------------------------
logger.info(f"Loading PDFs from: {DATA_DIR}")
pdf_docs: List[Document] = []
try:
    loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyMuPDFLoader)
    pdf_docs = loader.load()
    logger.info(f"Loaded {len(pdf_docs)} PDF documents.")
except Exception as e:
    logger.exception(f"Error loading PDFs: {e}")

# Chunk PDFs (KEDB)
pdf_chunks: List[Document] = []
if pdf_docs:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=70)
    # Attach source metadata (file path) for transparency
    for d in pdf_docs:
        if "source" not in d.metadata:
            d.metadata["source"] = d.metadata.get("file_path", d.metadata.get("source", "unknown"))
    pdf_chunks = splitter.split_documents(pdf_docs)
logger.info(f"Prepared {len(pdf_chunks)} PDF chunks.")



# OPTIONAL: Normalize PDF chunk text prior to embedding (light cleaning)
#if pdf_chunks and CLEAN_TEXT_ENABLED:
#  for i, d in enumerate(pdf_chunks):
#     redacted = redact_pii(d.page_content or "")
#        pdf_chunks[i] = Document(page_content=clean_text_for_embedding(redacted), metadata=d.metadata)

#logger.info(f"Prepared {len(pdf_chunks)} PDF chunks.")

# ---------------------------
# Load CSVs (Historical incidents)
# ---------------------------
historical_docs: List[Document] = []
csv_paths = glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)

for path in csv_paths:
    try:
        df = pd.read_csv(path).fillna("")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1").fillna("")

    # Ensure flexible: we will combine ALL columns into a single block
    df_cols = list(df.columns)

    for _, row in df.iterrows():
        # Extract key fields (for metadata/display)
        incident = str(row.get(CSV_ID, "")).strip()
        title    = str(row.get(CSV_TITLE, "")).strip()
        desc     = str(row.get(CSV_DESC, "")).strip()
        resol    = str(row.get(CSV_RES, "")).strip()
        work     = str(row.get(CSV_WORK, "")).strip()

        if not title:
            if desc:
                title = (desc.split(".")[0])[:120]
            else:
                title = "No title"

        # Build a combined text from ALL columns so retrieval can hit any column
        combined_parts: List[str] = []
        for col in df_cols:
            try:
                val = str(row.get(col, "")).strip()
            except Exception:
                val = ""
            if val:
                combined_parts.append(f"{col}: {val}")

        # 1) Combined raw content (all columns)
        content_raw = "\n".join(combined_parts).strip()

        # 2) PII redaction first (to mask emails, phones, etc.)
        content_redacted = redact_pii(content_raw)

        # 3) Cleaning for embeddings (URLs, noise, special chars, stopwords)
        content_clean = clean_text_for_embedding(content_redacted)

        metadata = {
            "incident_id": incident,  # keep exact ID as-is in metadata
            "title": title,           # original (uncleaned) title kept for display
            "resolution": resol if resol else "",
            "worknote": work if work else "",
            "source": path,
        }

        # Store cleaned combined text for embedding
        historical_docs.append(Document(page_content=content_clean, metadata=metadata))

logger.info(f"Loaded {len(historical_docs)} historical CSV incidents.")

# ---------------------------
# Chroma setup (two collections)
# ---------------------------
try:
    client = chromadb.PersistentClient(path=PERSIST_DIR)
except Exception:
    client = None
    logger.warning("Chroma PersistentClient unavailable; vector stores will init on demand.")

def reset_collection_if_requested(name: str):
    if not client:
        return
    try:
        names = [c.name for c in client.list_collections()]
        if name in names and RESET_DB:
            client.delete_collection(name)
            logger.info(f"[RESET] Deleted collection: {name}")
    except Exception as e:
        logger.warning(f"Could not reset collection {name}: {e}")

reset_collection_if_requested(KEDB_COLLECTION)
reset_collection_if_requested(HIST_COLLECTION)

kedb_store: Optional[Chroma] = None
hist_store: Optional[Chroma] = None

# KEDB vector store
if pdf_chunks:
    kedb_store = Chroma.from_documents(
        documents=pdf_chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name=KEDB_COLLECTION
    )
else:
    logger.warning("No KEDB PDF chunks found; PDF path will be skipped.")



# Historical CSV vector store
if historical_docs:
    hist_store = Chroma.from_documents(
        documents=historical_docs,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name=HIST_COLLECTION
    )
else:
    logger.warning("No CSV incidents found; CSV path will be skipped.")

# ---------------------------
# Similarity helpers (normalize distance -> similarity [0..1])
# ---------------------------
def normalize_distance(distance: float) -> float:
    """
    Chroma: cosine distance = 1 - cosine_similarity
    cosine_similarity ∈ [-1,1] -> distance ∈ [0,2]
    Normalize to [0..1]: sim = 1 - distance/2
    """
    try:
        d = float(distance)
    except Exception:
        return 0.0
    sim = 1.0 - (d / 2.0)
    if sim < 0.0: sim = 0.0
    if sim > 1.0: sim = 1.0
    return sim

def search_with_norm_scores(vs: Optional[Chroma], query: str, k: int = 5) -> List[Tuple[Document, float, float]]:
    """
    Returns list of (doc, normalized_similarity[0..1], raw_distance)
    """
    if vs is None:
        return []
    try:
        raw = vs.similarity_search_with_score(query, k=k)
        out: List[Tuple[Document, float, float]] = []
        for doc, distance in raw:
            sim = normalize_distance(distance)
            out.append((doc, sim, float(distance)))
        return out
    except Exception as e:
        logger.exception(f"search_with_norm_scores failed: {e}")
        return []

# ---------------------------
# Safety-aware System Prompt (RAG for KEDB only)
# ---------------------------
base_system_prompt = """
You are a helpful, professional assistant for IT operations.

SAFETY GUARDRAILS (must follow strictly):
- Do NOT provide harmful, illegal, violent, or age-inappropriate content.
- Decline hacking/exploitation guidance, weapons, hate or harassment.
- Avoid medical, legal, or financial advice; if asked, provide a brief, general disclaimer and recommend contacting qualified professionals.
- If input is unsafe or unrelated to SOP/IT context, politely refuse and offer to help with SOP or incident history.
- If you use general knowledge to fill small gaps, start with: "Based on general knowledge:".

CONTEXTUAL ANSWERING:
- Use the provided Context as the main source. Do not hallucinate.
- If the Context contains a URL, include the URL verbatim on its own line.
- Do NOT mention internal chunk labels or page numbers.
- Provide concise steps. If no useful context for the question, answer exactly:
"Please raise a ticket in service now https://www.servicenow.com/"

Context:
{context}
"""

prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(base_system_prompt),
    MessagesPlaceholder("chat_history"),
    HumanMessagePromptTemplate.from_template("Question:\n{input}\n\nAnswer:")
])


# ---------------------------
# Concurrent retrieval utilities
# ---------------------------
_executor = ThreadPoolExecutor(max_workers=4)

async def _search_async(vs, query: str, k: int = 5):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, search_with_norm_scores, vs, query, k)

def _best_or_none(matches, threshold: float):
    """Return (best_doc, best_sim, best_dist, sorted_matches) or None if below threshold or empty."""
    if not matches:
        return None
    sorted_matches = sorted(matches, key=lambda x: x[1], reverse=True)
    best_doc, best_sim, best_dist = sorted_matches[0]
    if best_sim < threshold:
        return None
    return (best_doc, best_sim, best_dist, sorted_matches)

def _format_sources_footer(matches):
    lines = []
    for d, sim, _ in matches:
        src = d.metadata.get("source", "unknown")
        lines.append(f"- {os.path.basename(src)} ({sim:.0%} similar)")
    return "\n\nSources:\n" + "\n".join(lines) if lines else ""

def build_context_from_docs(matches, max_docs: int = 5) -> str:
    """
    Generic context builder used for both PDF chunks and CSV rows since both are LangChain Documents.
    Uses page_content from each Document.
    """
    matches = matches[:max_docs]
    body = "\n\n".join(d.page_content for (d, _, __) in matches)
    footer = _format_sources_footer(matches)
    return body + footer

async def dual_retrieve(user_text: str, k_pdf: int = 6, k_csv: int = 5):
    """
    Run KEDB and HIST searches concurrently and return a structured result where each side can be None.
    """
    kedb_task = _search_async(kedb_store, user_text, k=k_pdf)
    hist_task = _search_async(hist_store, user_text, k=k_csv)
    kedb_matches, hist_matches = await asyncio.gather(kedb_task, hist_task, return_exceptions=False)

    kedb_best = _best_or_none(kedb_matches, KEDB_SIM_THRESHOLD)
    hist_best = _best_or_none(hist_matches, HIST_SIM_THRESHOLD)

    result = {
        "kedb": {
            "matches": kedb_matches,
            "best": kedb_best  # tuple or None
        },
        "hist": {
            "matches": hist_matches,
            "best": hist_best  # tuple or None
        }
    }
    return result

def pick_global_winner(dual_result):
    """
    Picks the single best source across KEDB/HIST by similarity, ignoring None entries.
    Returns: ("kedb" or "hist", best_tuple) or (None, None) if neither qualifies.
    """
    candidates = []
    if dual_result["kedb"]["best"]:
        candidates.append(("kedb", dual_result["kedb"]["best"]))
    if dual_result["hist"]["best"]:
        candidates.append(("hist", dual_result["hist"]["best"]))

    if not candidates:
        return None, None

    # candidate[1] is (doc, sim, dist, sorted_matches)
    winner = max(candidates, key=lambda c: c[1][1])  # compare on similarity
    return winner

# ---------------------------
# KEDB: RAG runner (LLM) + token usage audit
# ---------------------------
def _estimate_tokens(text: str) -> int:
    """
    Fallback token estimator when provider usage is unavailable.
    Heuristic: ~4 chars per token (safe for ballpark).
    """
    if not text:
        return 0
    return int(math.ceil(len(text) / 4.0))

def _extract_usage_from_result(result_obj: Any) -> Dict[str, Any]:
    """
    Try to pull token usage from LangChain AIMessage (if provider returns it).
    Falls back to empty dict when not available.
    """
    usage: Dict[str, Any] = {}
    try:
        # Common place in LangChain messages
        meta = getattr(result_obj, "response_metadata", None)
        if isinstance(meta, dict):
            # Attempt several likely keys used by providers
            if "token_usage" in meta:
                usage = meta["token_usage"] or {}
            elif "usage" in meta:
                usage = meta["usage"] or {}
            else:
                usage = meta  # last resort: dump all metadata
    except Exception:
        pass
    return usage

def run_rag_with_context(context: str, user_text: str, history_obj: InMemoryChatMessageHistory,
                         audit_ctx: Dict[str, Any]) -> Optional[str]:
    """
    RAG runner used for KEDB (PDF) context. Adds audit logs around the LLM call.
    Returns text or None.
    """
    # Build messages once to estimate prompt size
    try:
        messages = prompt_template.format_messages(
            context=context,
            input=user_text,
            chat_history=history_obj.messages
        )
    except Exception as e:
        logger.exception(f"Prompt formatting failed: {e}")
        return None

    # Rough prompt text for estimation (safe: no PII, but we scrub if configured)
    prompt_text = f"{context}\n\nQuestion:\n{user_text}"
    prompt_preview = redact_pii(prompt_text) if AUDIT_LOG_PII_SCRUB else prompt_text

    start = time.time()
    result = None
    answer = None
    error_str = None
    try:
        result = llm.invoke(messages)
        answer = getattr(result, "content", str(result)).strip()
    except Exception as e:
        error_str = str(e)
        logger.exception(f"KEDB RAG LLM failed: {e}")
    end = time.time()

    # Usage extraction or estimation
    usage_meta = _extract_usage_from_result(result) if result else {}
    got_exact = False
    prompt_tokens = None
    completion_tokens = None
    total_tokens = None

    # Try common fields
    if isinstance(usage_meta, dict):
        for k in ["prompt_tokens", "input_tokens"]:
            if usage_meta.get(k) is not None:
                prompt_tokens = int(usage_meta.get(k))
        for k in ["completion_tokens", "output_tokens"]:
            if usage_meta.get(k) is not None:
                completion_tokens = int(usage_meta.get(k))
        for k in ["total_tokens", "total"]:
            if usage_meta.get(k) is not None:
                total_tokens = int(usage_meta.get(k))
        got_exact = any(v is not None for v in [prompt_tokens, completion_tokens, total_tokens])

    if not got_exact:
        # Estimate based on text sizes
        prompt_tokens = _estimate_tokens(prompt_text)
        completion_tokens = _estimate_tokens(answer or "")
        total_tokens = prompt_tokens + completion_tokens

    audit_log("llm_call", {
        **audit_ctx,
        "model": "llama-3.1-8b-instant",
        "duration_ms": int((end - start) * 1000),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "usage_meta": usage_meta if usage_meta else None,
        "estimated_usage": not got_exact,
        "prompt_preview": safe_truncate(prompt_preview, 300),
        "answer_preview": safe_truncate(redact_pii(answer or "") if AUDIT_LOG_PII_SCRUB else (answer or ""), 300),
        "error": error_str
    })

    if error_str or not answer or answer.strip() == FALLBACK_LINE:
        return None
    return answer

# ---------------------------
# HIST: Deterministic formatting (NO LLM)
# ---------------------------
def format_hist_answer(sorted_matches: List[Tuple[Document, float, float]]) -> str:
    """
    Returns the historical best-incident answer in the exact required format:
    I found {N} similar past incidents, and the best match looks {XX}% similar.

    📝 Incident ID: {id} 📌 Issue Summary: {title}

    Here’s what helped resolve it earlier:

    ✨ Resolution Applied: {resolution}

    If this seems relevant, feel free to try the same steps.

    Are you happy with the solution ?
    """
    total_candidates = len(sorted_matches)
    if total_candidates == 0:
        return (
            "I checked past incidents, but none seemed close to your issue. "
            "Try adding more details (error codes, service/component, recent changes), "
            "or you can raise a ServiceNow ticket:\nhttps://www.servicenow.com/"
        )

    best_doc, best_similarity, _ = sorted_matches[0]
    m = best_doc.metadata or {}
    incident = m.get("incident_id", "N/A")
    title    = m.get("title", "No summary available")
    resol    = (m.get("resolution") or "").strip()
    if not resol:
        resol = "The earlier record did not include a resolution note."

    sim_pct = int(round(best_similarity * 100))

    # Exact phrasing and emojis as requested
    return (
        f"I found {total_candidates} similar past incidents, and the best match looks {sim_pct}% similar.\n\n"
        f"📝 Incident ID: {incident} 📌 Issue Summary: {title}\n\n"
        f"Here’s what helped resolve it earlier:\n\n"
        f"✨ Resolution Applied: {resol}\n\n"
        f"If this seems relevant, feel free to try the same steps.\n\n"
        f"Are you happy with the solution ?"
    )

# ---------------------------
# Advice disclaimers (non-medical/legal/financial)
# ---------------------------
DISCLAIMER = (
    "\n\n*Note: I can’t provide medical, legal, or financial advice. For domain-specific guidance, "
    "please consult qualified professionals.*"
)

def maybe_add_disclaimer(text: str, user_text: str) -> str:
    if not ADVICE_DISCLAIMERS:
        return text
    # Extremely simple trigger (expand as needed)
    triggers = ["legal", "lawsuit", "diagnosis", "medical", "tax", "finance", "investment"]
    if any(t in user_text.lower() for t in triggers):
        return text + DISCLAIMER
    return text

# ---------------------------
# Endpoints
# ---------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest, request: Request):
    metrics["requests_total"] += 1

    # Rate limiting key: prefer session_id; fallback to client IP
    client_ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown").split(",")[0].strip()
    rate_key = req.session_id or client_ip or "anonymous"
    if not rate_limit_check(rate_key):
        # Audit: rate limited
        audit_log("rate_limited", {
            "client_ip": client_ip,
            "session_id": req.session_id,
            "reason": "per-window limit exceeded",
        })
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a bit and try again.")

    session_id = req.session_id or str(uuid.uuid4())
    history_obj = get_session_history(session_id)

    user_text_raw = (req.message or "").strip()
    if not user_text_raw:
        raise HTTPException(status_code=400, detail="Empty message.")

    # Caller identification (traceability)
    user_id = request.headers.get("x-user-id", None)
    user_agent = request.headers.get("user-agent", "")
    correlation_id = str(uuid.uuid4())

    # Privacy-friendly logging (do not log full content)
    logger.info(f"Session {session_id[:8]} - Received: {safe_truncate(user_text_raw)} (hash={hash_text(user_text_raw)})")

    # Audit request envelope
    audit_log("chat_request", {
        "correlation_id": correlation_id,
        "session_id": session_id,
        "user_id": user_id,
        "client_ip": client_ip,
        "user_agent": safe_truncate(user_agent, 200),
        "message_hash": hash_text(user_text_raw),
        "message_preview": safe_truncate(redact_pii(user_text_raw) if AUDIT_LOG_PII_SCRUB else user_text_raw, 240)
    })

    # Safety (input)
    unsafe_category = is_input_unsafe(user_text_raw)
    if unsafe_category:
        metrics["blocked_inputs"] += 1
        refusal = refusal_message(unsafe_category)
        history_obj.add_user_message("[blocked for safety]")
        history_obj.add_ai_message(refusal)
        serialized = serialize_history(history_obj)

        # Audit refusal
        audit_log("safety_refusal_input", {
            "correlation_id": correlation_id,
            "session_id": session_id,
            "user_id": user_id,
            "category": unsafe_category
        })

        metrics["refusals_total"] += 1
        return ChatResponse(answer=refusal, session_id=session_id, history=serialized)

    # Add user message to history
    history_obj.add_user_message(user_text_raw)

    # --- Concurrent retrieval across both sources ---
    dual_result = await dual_retrieve(user_text_raw, k_pdf=6, k_csv=5)

    # Audit retrieval diagnostics
    kedb_matches = dual_result.get("kedb", {}).get("matches") or []
    hist_matches = dual_result.get("hist", {}).get("matches") or []
    kedb_top = max((sim for (_, sim, __) in kedb_matches), default=0.0)
    hist_top = max((sim for (_, sim, __) in hist_matches), default=0.0)
    audit_log("retrieval_result", {
        "correlation_id": correlation_id,
        "session_id": session_id,
        "user_id": user_id,
        "kedb_candidates": len(kedb_matches),
        "kedb_top_similarity": round(kedb_top, 4),
        "kedb_threshold": KEDB_SIM_THRESHOLD,
        "hist_candidates": len(hist_matches),
        "hist_top_similarity": round(hist_top, 4),
        "hist_threshold": HIST_SIM_THRESHOLD
    })

    # Winner selection
    winner_key, winner_tuple = pick_global_winner(dual_result)
    if winner_key is None:
        # Neither source cleared thresholds or no candidates present at all
        metrics["fallbacks_total"] += 1
        safe_answer = FALLBACK_LINE
        history_obj.add_ai_message(safe_answer)
        trim_history(history_obj)
        serialized = serialize_history(history_obj)

        audit_log("winner_none_fallback", {
            "correlation_id": correlation_id,
            "session_id": session_id,
            "user_id": user_id
        })

        return ChatResponse(answer=safe_answer, session_id=session_id, history=serialized)

    # winner_tuple = (best_doc, best_sim, best_dist, sorted_matches)
    best_doc, best_sim, _, sorted_matches = winner_tuple

    # Audit winner
    winner_meta = best_doc.metadata or {}
    audit_log("winner_selected", {
        "correlation_id": correlation_id,
        "session_id": session_id,
        "user_id": user_id,
        "winner": winner_key,
        "best_similarity": round(best_sim, 4),
        "kedb_candidates": len(kedb_matches),
        "hist_candidates": len(hist_matches),
        "kedb_top_similarity": round(kedb_top, 4),
        "hist_top_similarity": round(hist_top, 4),
        "incident_id": winner_meta.get("incident_id") if winner_key == "hist" else None,
        "source_file": os.path.basename(winner_meta.get("source", "")) if winner_meta.get("source") else None
    })

    if winner_key == "kedb":
        # Build context and call LLM (original RAG behavior)
        context = build_context_from_docs(sorted_matches, max_docs=5)
        answer = run_rag_with_context(
            context, user_text_raw, history_obj,
            audit_ctx={
                "correlation_id": correlation_id,
                "session_id": session_id,
                "user_id": user_id,
                "source": "kedb"
            }
        )
        
        if answer:
        # ✅ Apply disclaimer → add to history → trim → serialize → return
           pdf_answer = maybe_add_disclaimer(answer, user_text_raw)
           history_obj.add_ai_message(pdf_answer)
           trim_history(history_obj)
           serialized = serialize_history(history_obj)
           return ChatResponse(answer=pdf_answer, session_id=session_id, history=serialized)
        else:
            metrics["fallbacks_total"] += 1
            safe_answer = FALLBACK_LINE
            history_obj.add_ai_message(safe_answer)
            trim_history(history_obj)
            serialized = serialize_history(history_obj)

            audit_log("kedb_fallback", {
                "correlation_id": correlation_id,
                "session_id": session_id,
                "user_id": user_id
            })

            return ChatResponse(answer=safe_answer, session_id=session_id, history=serialized)
    else:
        # HIST path: deterministic, formatted answer — NO LLM
        hist_sorted = sorted(hist_matches, key=lambda x: x[1], reverse=True)
        answer = format_hist_answer(hist_sorted)

        # Audit HIST response envelope
        audit_log("hist_answer", {
            "correlation_id": correlation_id,
            "session_id": session_id,
            "user_id": user_id,
            "total_candidates": len(hist_sorted),
            "best_similarity": int(round(best_sim * 100)),
            "incident_id": winner_meta.get("incident_id"),
            "title_hash": hash_text(winner_meta.get("title", "")) if winner_meta.get("title") else None,
            "source_file": os.path.basename(winner_meta.get("source", "")) if winner_meta.get("source") else None,
            "answer_preview": safe_truncate(redact_pii(answer) if AUDIT_LOG_PII_SCRUB else answer, 240)
        })

    # Safety (output)
    out_unsafe = is_output_unsafe(answer)
    if out_unsafe:
        metrics["blocked_outputs"] += 1
        refusal = refusal_message(out_unsafe)
        history_obj.add_ai_message(refusal)
        serialized = serialize_history(history_obj)
        metrics["refusals_total"] += 1

        audit_log("safety_refusal_output", {
            "correlation_id": correlation_id,
            "session_id": session_id,
            "user_id": user_id,
            "category": out_unsafe
        })

        return ChatResponse(answer=refusal, session_id=session_id, history=serialized)

    # Finalize
    answer = maybe_add_disclaimer(answer, user_text_raw)
    history_obj.add_ai_message(answer)
    trim_history(history_obj)
    serialized = serialize_history(history_obj)

    audit_log("response_sent", {
        "correlation_id": correlation_id,
        "session_id": session_id,
        "user_id": user_id,
        "answer_type": "kedb" if winner_key == "kedb" else "hist",
        "answer_preview": safe_truncate(redact_pii(answer) if AUDIT_LOG_PII_SCRUB else answer, 240)
    })

    return ChatResponse(answer=answer, session_id=session_id, history=serialized)

@app.get("/history/{session_id}")
def get_history(session_id: str):
    history_obj = chat_sessions.get(session_id)
    return {"session_id": session_id, "history": serialize_history(history_obj) if history_obj else []}

@app.post("/reset/{session_id}")
def reset_session(session_id: str):
    # Privacy-friendly reset: create a new session; old one will be GC'ed in-memory
    new_session_id = str(uuid.uuid4())
    return {"session_id": new_session_id, "status": "reset"}

# Data deletion request (explicit)
@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    if session_id in chat_sessions:
        del chat_sessions[session_id]
    return {"session_id": session_id, "status": "deleted"}

# Monitoring endpoint (don’t expose in prod without auth)
@app.get("/metrics")
def get_metrics():
    return metrics

# Policy transparency
@app.get("/policy")
def get_policy():
    return {
        "safety_enabled": SAFETY_ENABLED,
        "pii_redaction_enabled": PII_REDACT_ENABLED,
        "advice_disclaimers": ADVICE_DISCLAIMERS,
        "rate_limit": {"window_seconds": RATE_WINDOW_SECONDS, "limit": RATE_LIMIT_REQUESTS},
        "thresholds": {
            "KEDB_SIM_THRESHOLD": KEDB_SIM_THRESHOLD,
            "HIST_SIM_THRESHOLD": HIST_SIM_THRESHOLD
        },
        "fallback_text": FALLBACK_LINE,
        "notes": "This API uses retrieval-augmented generation from PDFs and CSVs with safety checks, text cleaning, and PII redaction. KEDB uses RAG; HIST uses a deterministic formatted answer.",
        "audit_logging": {
            "enabled": AUDIT_LOG_ENABLED,
            "file": AUDIT_LOG_FILE
        }
    }