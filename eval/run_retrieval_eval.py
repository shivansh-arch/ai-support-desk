"""How often does search find the right help page? Run from the repo root:

    python -m eval.run_retrieval_eval            # keyword search (BM25) only
    python -m eval.run_retrieval_eval --dense    # hybrid: BM25 + embeddings, plus threshold calibration

hit@1 = the right page is ranked first, hit@3 = it is in the top 3,
MRR = mean of 1/rank (0 when it's missing). Higher is better for all three.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from app.config import Settings
from app.ingest import load_docs
from app.retrieval import HybridRetriever, build_embedder

HERE = Path(__file__).parent


def load_questions() -> list[dict]:
    return [json.loads(line) for line in (HERE / "retrieval_questions.jsonl").read_text().splitlines() if line.strip()]


def evaluate(retriever: HybridRetriever, questions: list[dict], k: int = 6):
    hit1 = hit3 = rr = 0.0
    misses = []
    for item in questions:
        ranked_docs = list(dict.fromkeys(h.chunk.doc_id for h in retriever.search(item["q"], k=k)))
        rank = ranked_docs.index(item["doc"]) + 1 if item["doc"] in ranked_docs else None
        hit1 += rank == 1
        hit3 += bool(rank and rank <= 3)
        rr += 1 / rank if rank else 0.0
        if rank != 1:
            misses.append((item["q"], item["doc"], ranked_docs[:3]))
    n = len(questions)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "MRR": rr / n}, misses


def calibrate(retriever: HybridRetriever, questions: list[dict]) -> None:
    """Find a MIN_DENSE_SCORE that keeps real questions and rejects off-topic ones."""
    off_topic = [q for q in (HERE / "off_topic_questions.txt").read_text().splitlines() if q.strip()]

    def best_dense(q: str) -> float:
        return max(h.dense for h in retriever.search(q, k=6))

    on = sorted(best_dense(item["q"]) for item in questions)
    off = sorted(best_dense(q) for q in off_topic)
    print("\nBest dense similarity per question")
    print(f"  real questions: min {on[0]:.3f}  median {statistics.median(on):.3f}")
    print(f"  off-topic:      max {off[-1]:.3f}  median {statistics.median(off):.3f}")

    best = max((t / 1000 for t in range(300, 951)),
               key=lambda t: sum(s >= t for s in on) + sum(s < t for s in off))
    kept = sum(s >= best for s in on)
    rejected = sum(s < best for s in off)
    print(f"  suggested MIN_DENSE_SCORE = {best:.3f}: keeps {kept}/{len(on)} real questions, "
          f"rejects {rejected}/{len(off)} off-topic ones")
    print("  (Questions with shared keywords still pass the BM25 gate; the LLM's NO_ANSWER is the last gate.)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true", help="add embeddings (downloads a ~70 MB model once)")
    args = parser.parse_args()

    settings = Settings()
    chunks = load_docs(settings.docs_dir)
    questions = load_questions()

    rows = [("BM25 only", HybridRetriever(chunks))]
    if args.dense:
        embedder = build_embedder(True, settings.embed_model)
        if embedder is None:
            raise SystemExit("Could not load the embedding model. Is fastembed installed?")
        rows.append(("Hybrid (BM25 + embeddings)", HybridRetriever(chunks, embedder)))

    print(f"{len(questions)} questions, {len(chunks)} chunks from {settings.docs_dir.name}/\n")
    print(f"{'Retriever':<28}{'hit@1':>8}{'hit@3':>8}{'MRR':>8}")
    all_misses = {}
    for name, retriever in rows:
        scores, misses = evaluate(retriever, questions)
        all_misses[name] = misses
        print(f"{name:<28}{scores['hit@1']:>8.0%}{scores['hit@3']:>8.0%}{scores['MRR']:>8.2f}")

    for name, misses in all_misses.items():
        if misses:
            print(f"\nNot ranked first by {name}:")
            for q, want, got in misses:
                print(f"  - {q!r}: wanted {want}, got {got or 'nothing'}")

    if args.dense:
        calibrate(rows[-1][1], questions)


if __name__ == "__main__":
    main()
