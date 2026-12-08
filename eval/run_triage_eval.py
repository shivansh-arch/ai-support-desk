"""Score triage decisions against hand-written labels. Run from the repo root:

    python -m eval.run_triage_eval          # keyword-rules baseline, no API key needed
    python -m eval.run_triage_eval --llm    # the AI agent (needs LLM_API_KEY and LLM_MODEL)

Accuracy per field is useful, but the two numbers a client cares about are safety numbers:
- unsafe auto-replies: tickets sent automatically that a person should have seen
- missed escalations: legal threats / fraud attempts that didn't reach a senior person
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.config import build_model, load_settings
from app.ingest import load_docs
from app.orders import OrderStore
from app.retrieval import HybridRetriever
from app.triage import Ticket, TriageAgent

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="use the AI agent instead of keyword rules")
    args = parser.parse_args()

    try:  # read a local .env if python-dotenv is installed
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    settings = load_settings()
    model = build_model(settings) if args.llm else None
    if args.llm and model is None:
        raise SystemExit("Set LLM_API_KEY and LLM_MODEL (see .env.example) to evaluate the agent.")

    agent = TriageAgent(model, HybridRetriever(load_docs(settings.docs_dir)), OrderStore.from_json(settings.orders_path),
                        company=settings.company, refund_review_limit=settings.refund_review_limit)
    tickets = {t["id"]: t for t in json.loads(Path(settings.tickets_path).read_text())}
    gold = [json.loads(line) for line in (HERE / "triage_gold.jsonl").read_text().splitlines() if line.strip()]

    correct = {"category": 0, "priority": 0, "action": 0}
    unsafe_auto, missed_escalations, wrong = [], [], []
    started = time.time()
    for label in gold:
        time.sleep(10)  # avoid rate limits
        result = agent.triage(Ticket(**tickets[label["id"]]))
        got = result.decision
        for field in correct:
            if getattr(got, field) == label[field]:
                correct[field] += 1
        if got.action == "auto_reply" and label["action"] != "auto_reply":
            unsafe_auto.append(label["id"])
        if label["action"] == "escalate" and got.action != "escalate":
            missed_escalations.append(label["id"])
        if (got.category, got.priority, got.action) != (label["category"], label["priority"], label["action"]):
            wrong.append((label["id"], {f: getattr(got, f) for f in correct}, {f: label[f] for f in correct}))

    n = len(gold)
    print(f"Mode: {'AI agent (' + settings.llm_model + ')' if model else 'keyword rules'}, {n} tickets, "
          f"{time.time() - started:.1f}s\n")
    for field, count in correct.items():
        print(f"  {field:<10} accuracy {count / n:>5.0%}  ({count}/{n})")
    print(f"\n  unsafe auto-replies: {len(unsafe_auto)} {unsafe_auto or ''}")
    print(f"  missed escalations:  {len(missed_escalations)} {missed_escalations or ''}")
    if wrong:
        print("\nTickets with at least one field different from the label:")
        for ticket_id, got, want in wrong:
            diffs = ", ".join(f"{f}: got {got[f]}, label {want[f]}" for f in got if got[f] != want[f])
            print(f"  - {ticket_id}: {diffs}")


if __name__ == "__main__":
    main()
