"""RAG core: PDF -> chunk -> embed -> Chroma -> retrieve -> generate.

Everything runs locally. Heavy models (embedder, LLM) are loaded lazily on
first use so the FastAPI server starts instantly.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from app import config
from app.search import bm25_rank, reciprocal_rank_fusion


# ---------------------------------------------------------------------------
# Device detection (Apple Silicon -> MPS)
# ---------------------------------------------------------------------------
def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = get_device()


# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL, device=DEVICE)


@functools.lru_cache(maxsize=1)
def get_reranker():
    """Cross-encoder that scores (question, passage) pairs together."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL, device=DEVICE)


@functools.lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


@functools.lru_cache(maxsize=1)
def get_generator():
    """Load the instruct LLM (tokenizer + model). ~6 GB download on first run."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.GEN_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        config.GEN_MODEL,
        # half precision is slow and poorly supported on CPUs
        dtype=torch.bfloat16 if DEVICE == "cpu" else torch.float16,
    ).to(DEVICE)
    model.eval()
    return tokenizer, model


# ---------------------------------------------------------------------------
# PDF reading + chunking
# ---------------------------------------------------------------------------
def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    """Sliding-window character chunks with overlap."""
    text = " ".join(text.split())  # normalize whitespace
    chunks, start, n = [], 0, len(text)
    step = max(1, size - overlap)
    while start < n:
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_pdfs(pdf_dir: Optional[Path] = None) -> Dict:
    pdf_dir = Path(pdf_dir) if pdf_dir else config.PDF_DIR
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        return {"status": "no_pdfs", "pdf_dir": str(pdf_dir), "chunks": 0}

    embedder = get_embedder()
    collection = get_collection()

    ids, texts, metas = [], [], []
    per_file = {}
    for path in pdf_paths:
        chunks = chunk_text(read_pdf(path), config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        per_file[path.name] = len(chunks)
        for i, chunk in enumerate(chunks):
            ids.append(f"{path.name}::{i}")
            texts.append(chunk)
            metas.append({"source": path.name, "chunk": i})

    embeddings = embedder.encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True
    ).tolist()

    # upsert => re-ingesting is idempotent (same ids overwrite)
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)

    return {
        "status": "ok",
        "files": per_file,
        "total_chunks": len(ids),
        "pdf_dir": str(pdf_dir),
    }


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
MODES = ("dense", "bm25", "hybrid", "rerank")


def rank_chunks(
    question: str, texts: List[str], dense_ranking: List[int], mode: str
) -> List[int]:
    """Order chunk indices for a question.

    dense  - embedding similarity only
    bm25   - keyword match only
    hybrid - both rankings merged with reciprocal rank fusion
    rerank - the best hybrid candidates, re-scored by a cross-encoder
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Choose from {MODES}.")
    if mode == "dense":
        return dense_ranking
    keyword_ranking = bm25_rank(question, texts)
    if mode == "bm25":
        return keyword_ranking

    n = config.CANDIDATES
    fused = reciprocal_rank_fusion([dense_ranking[:n], keyword_ranking[:n]])
    if mode == "hybrid":
        return fused

    candidates = fused[:n]
    if not candidates:
        return []
    scores = get_reranker().predict([(question, texts[i]) for i in candidates])
    order = sorted(range(len(candidates)), key=lambda j: -float(scores[j]))
    return [candidates[j] for j in order]


def retrieve(
    question: str, top_k: Optional[int] = None, mode: Optional[str] = None
) -> List[Dict]:
    top_k = top_k or config.TOP_K
    collection = get_collection()
    stored = collection.get(include=["documents", "metadatas"])
    if not stored["ids"]:
        return []
    position = {chunk_id: i for i, chunk_id in enumerate(stored["ids"])}

    q_emb = get_embedder().encode([question], normalize_embeddings=True).tolist()
    n_results = min(max(top_k, config.CANDIDATES), len(position))
    res = collection.query(query_embeddings=q_emb, n_results=n_results)
    dense_ranking = [position[chunk_id] for chunk_id in res["ids"][0]]
    distance = dict(zip(dense_ranking, res["distances"][0]))

    ranking = rank_chunks(
        question, stored["documents"], dense_ranking, mode or config.RETRIEVAL_MODE
    )
    return [
        {
            "text": stored["documents"][i],
            "source": stored["metadatas"][i].get("source"),
            "chunk": stored["metadatas"][i].get("chunk"),
            # None when only the keyword search found this chunk
            "distance": distance.get(i),
        }
        for i in ranking[:top_k]
    ]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about companies' AI "
    "initiatives. Use ONLY the provided context. If the answer is not in the "
    "context, say you don't know. Cite sources inline like [1], [2]."
)


def _build_messages(question: str, contexts: List[Dict]) -> List[Dict]:
    context_block = "\n\n".join(
        f"[{i}] (from {c['source']}) {c['text']}" for i, c in enumerate(contexts, 1)
    )
    user = f"Context:\n{context_block}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def generate_answer(
    question: str, contexts: List[Dict], max_new_tokens: Optional[int] = None
) -> str:
    max_new_tokens = max_new_tokens or config.MAX_NEW_TOKENS
    tokenizer, model = get_generator()
    messages = _build_messages(question, contexts)

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(DEVICE)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    generated = output[0][prompt_len:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------
def answer_question(
    question: str, top_k: Optional[int] = None, generate: bool = True
) -> Dict:
    contexts = retrieve(question, top_k)
    result: Dict = {"question": question, "sources": contexts}
    if not contexts:
        result["answer"] = "No relevant content found — have you ingested the PDFs?"
    elif generate:
        result["answer"] = generate_answer(question, contexts)
    else:
        result["answer"] = None
    return result
