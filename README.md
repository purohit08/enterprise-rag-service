# Company AI-Initiatives — RAG Agent

[![CI](https://github.com/purohit08/enterprise-rag-service/actions/workflows/ci.yml/badge.svg)](https://github.com/purohit08/enterprise-rag-service/actions/workflows/ci.yml)

Local Retrieval-Augmented Generation over 5 company PDFs (AMZN, GOOGL, IBM,
MSFT, NVDA). Everything runs on-device — no API keys, no external calls.

Built **framework-free** on purpose — the full RAG pipeline (parse → chunk →
embed → store → retrieve → generate) is written directly against Chroma and
Hugging Face so every step is explicit and inspectable, rather than hidden
behind an orchestration library.

**Stack:** FastAPI + Uvicorn (backend) · Streamlit (UI) · Chroma (vector DB) ·
Hugging Face embeddings + LLM · PyPDF · PyTorch (Apple MPS).

## What this demonstrates
- End-to-end RAG without an orchestration framework — retrieval and prompting
  are hand-wired, not abstracted away.
- A clean service boundary: FastAPI backend (`/ingest`, `/query`) decoupled
  from the Streamlit UI.
- Fully local, reproducible inference on Apple Silicon (MPS).

## Retrieval results

37 questions, 139 chunks, run in GitHub Actions
([questions](eval/questions.jsonl), [raw results](eval/results.json)).

| Mode | Right chunk first (hit@1) | Right chunk in top 4 (hit@4) | MRR@10 |
|---|---|---|---|
| Embeddings only (v1 baseline) | 48.6% | 83.8% | 0.639 |
| Keyword only (BM25) | 51.4% | 83.8% | 0.662 |
| Hybrid (both, merged with RRF) | 59.5% | 86.5% | 0.721 |
| **Hybrid + cross-encoder re-ranking (default)** | **78.4%** | **94.6%** | **0.855** |

A chunk counts as correct only if it comes from the right PDF and contains a
specific piece of text chosen before any mode was run.

**What still fails:** two questions miss the top 4, both worded very differently
from the source. "How can a company find AI tools employees use without
approval?" never reaches the passage on "unsanctioned AI deployments".

**Limits:** this is a small, hand-labelled set that measures retrieval only. A chunk that answers the question in other
words is counted as wrong. Re-ranking also adds a second model to every query.

Run it yourself:
```bash
python -m eval.run_eval
```

## Answer results

The full pipeline, with Qwen2.5-3B writing the answers
([questions](eval/answers.jsonl), answers:
[embeddings only](eval/answers_dense.json), [re-ranked](eval/answers_rerank.json)).

| Mode | Correct answers | Declined when the PDFs have no answer |
|---|---|---|
| Embeddings only (v1 baseline) | 17 / 20 | 8 / 8 |
| **Hybrid + re-ranking (default)** | **20 / 20** | **8 / 8** |

**How to read this:** 20 out of 20 means these questions are now too easy to show
further progress, not that the system is always right. They are short factual
questions on 5 documents. Scoring matches text, with no LLM judge. The first
version passed two wrong answers, so phrases that mark a wrong claim were added
after reading the output, and both modes were scored with the final rules.

**What still fails:** the prompt asks for citations like [1], but only 7 of the 20
re-ranked answers include one.

```bash
python -m eval.run_answers rerank   # downloads a 6 GB model on first run
```

## Roadmap
Next steps: reliable citations, harder questions that need several documents,
**Langfuse** tracing, more data sources, and a multi-model router
(Azure OpenAI / OpenAI / Claude).

## Layout
```
app/
  config.py          # models, paths, chunk sizes
  rag.py             # PDF -> chunk -> embed -> Chroma -> retrieve -> generate
  search.py          # BM25 keyword search and rank fusion
  uploads.py         # upload file name checks
  main.py            # FastAPI endpoints
ui/
  streamlit_app.py   # web UI
eval/                # questions, runner and results
tests/               # unit tests
Companies-AI-Initiatives/   # the 5 source PDFs
```

## Setup (one time)

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

## Run

**1. Backend** (terminal 1):
```bash
uv run uvicorn app.main:app --reload
```

**2. Index the PDFs** (once, or after adding PDFs):
```bash
curl -X POST http://localhost:8000/ingest
```

**3. UI** (terminal 2):
```bash
uv run streamlit run ui/streamlit_app.py
```

Then open the Streamlit URL, click **Ingest / Re-index** if you haven't, and
ask questions.

## Models

| Role | Model | Notes |
|------|-------|-------|
| Embeddings | `BAAI/bge-small-en-v1.5` | small & fast |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | set `RETRIEVAL_MODE` to turn off |
| Generation | `Qwen/Qwen2.5-3B-Instruct` | ~6 GB, downloads on first query |

Change them in `app/config.py`.
