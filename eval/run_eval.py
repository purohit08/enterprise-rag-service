"""Compare retrieval modes on a fixed question set.

    python -m eval.run_eval

Each question names its source PDF and a short piece of text ("evidence") that
a correct chunk must contain. A chunk counts as correct only if it comes from
that PDF and contains that text. No LLM is involved, so runs are repeatable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from app import config, rag

QUESTIONS = Path(__file__).with_name("questions.jsonl")
RESULTS = Path(__file__).with_name("results.json")
MRR_DEPTH = 10


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def first_correct_rank(question: Dict, chunks: List[Dict], ranking: List[int]) -> int:
    """1-based rank of the first correct chunk, or 0 if it was not returned."""
    evidence = normalize(question["evidence"])
    for rank, i in enumerate(ranking, 1):
        chunk = chunks[i]
        if chunk["source"] == question["source"] and evidence in normalize(chunk["text"]):
            return rank
    return 0


def summarize(ranks: List[int]) -> Dict[str, float]:
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{config.TOP_K}": sum(0 < r <= config.TOP_K for r in ranks) / n,
        f"mrr@{MRR_DEPTH}": sum(1 / r for r in ranks if 0 < r <= MRR_DEPTH) / n,
    }


def main() -> None:
    questions = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line]
    chunks = [
        {"source": path.name, "text": text}
        for path in sorted(config.PDF_DIR.glob("*.pdf"))
        for text in rag.chunk_text(
            rag.read_pdf(path), config.CHUNK_SIZE, config.CHUNK_OVERLAP
        )
    ]
    texts = [c["text"] for c in chunks]
    for q in questions:
        if not first_correct_rank(q, chunks, list(range(len(chunks)))):
            raise SystemExit(f"No chunk contains the evidence for: {q['question']}")

    embedder = rag.get_embedder()
    chunk_vecs = embedder.encode(texts, batch_size=32, normalize_embeddings=True)
    question_vecs = embedder.encode(
        [q["question"] for q in questions], normalize_embeddings=True
    )
    dense = np.argsort(-(question_vecs @ chunk_vecs.T), axis=1).tolist()

    report = {"questions": len(questions), "chunks": len(chunks), "modes": {}, "ranks": {}}
    for mode in rag.MODES:
        ranks = [
            first_correct_rank(q, chunks, rag.rank_chunks(q["question"], texts, d, mode))
            for q, d in zip(questions, dense)
        ]
        report["modes"][mode] = {k: round(v, 3) for k, v in summarize(ranks).items()}
        report["ranks"][mode] = ranks

    RESULTS.write_text(json.dumps(report, indent=2) + "\n")
    names = list(next(iter(report["modes"].values())))
    print(f"{len(questions)} questions, {len(chunks)} chunks\n")
    print("| Mode | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for mode, scores in report["modes"].items():
        print(f"| {mode} | " + " | ".join(f"{scores[n]:.3f}" for n in names) + " |")
    print("\nRESULTS_JSON " + json.dumps(report))


if __name__ == "__main__":
    main()
