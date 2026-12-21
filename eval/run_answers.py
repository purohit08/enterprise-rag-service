"""Check the generated answers, end to end, for one retrieval mode.

    python -m eval.run_answers rerank

Two kinds of question:
- answerable: the answer must contain every listed fact (any accepted spelling)
  and none of the "reject" phrases, which mark a wrong claim
- unanswerable: the PDFs do not contain the answer, so the model should say so

Scoring is plain text matching, with no LLM judge. Every answer is saved so the
scores can be checked by reading them.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

QUESTIONS = Path(__file__).with_name("answers.jsonl")
MAX_NEW_TOKENS = 160
REFUSAL = re.compile(
    r"(don't|do not|doesn't|does not|didn't|did not|isn't|is not|not|no)\s+"
    r"(\w+\s+){0,4}?(know|contain|mention|provide|include|specif\w+|state|given|"
    r"available|information|disclosed)",
    re.IGNORECASE,
)


def has_facts(answer: str, facts: List[List[str]]) -> bool:
    text = " ".join(answer.lower().split())
    return all(any(option in text for option in options) for options in facts)


def is_correct(answer: str, question: Dict) -> bool:
    text = " ".join(answer.lower().split())
    wrong = any(phrase in text for phrase in question.get("reject", []))
    return has_facts(answer, question["facts"]) and not wrong


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(answer.replace("\u2019", "'")))


def score(rows: List[Dict]) -> Dict:
    answerable = [r for r in rows if r["facts"]]
    unanswerable = [r for r in rows if not r["facts"]]
    return {
        "correct": sum(is_correct(r["answer"], r) for r in answerable),
        "answerable": len(answerable),
        "declined": sum(is_refusal(r["answer"]) for r in unanswerable),
        "unanswerable": len(unanswerable),
    }


def main() -> None:
    from app import rag

    mode = sys.argv[1] if len(sys.argv) > 1 else "rerank"
    rag.ingest_pdfs()
    rows = []
    for line in QUESTIONS.read_text().splitlines():
        q = json.loads(line)
        start = time.time()
        contexts = rag.retrieve(q["question"], mode=mode)
        answer = rag.generate_answer(q["question"], contexts, MAX_NEW_TOKENS)
        rows.append({**q, "answer": answer})
        print(f"[{time.time() - start:.0f}s] {q['question']}\n    {answer}", flush=True)

    result = {"mode": mode, **score(rows), "rows": rows}
    out = Path(__file__).with_name(f"answers_{mode}.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("\nANSWERS_JSON " + json.dumps(result))


if __name__ == "__main__":
    main()
