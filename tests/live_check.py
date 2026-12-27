"""Live tests with the real model and LLM. Needs .env. Run: python tests/live_check.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import agent, rag  # noqa: E402

CASES = [("L1", "I want a refund for order ORD1001.", "refund_policy.txt"),
         ("L2", "My order ORD1002 is delayed. What happens now?", "shipping_policy.txt"),
         ("L3", "Please cancel order ORD1003.", "cancellation_policy.txt"),
         ("L4", "What is your student discount percentage?", None)]

client, failed = agent.make_client(), 0
real = {c["chunk_id"]: c["text"] for c in rag.load_chunks()}
for ticket_id, message, expected in CASES:
    r = agent.run_ticket({"ticket_id": ticket_id, "message": message}, client)
    print(agent.format_response(r))
    if expected:
        ok = (any(e["source_file"] == expected for e in r["evidence"])
              and all(real[e["chunk_id"]] == e["text"] for e in r["evidence"]))
    else:
        ok = r["reply"] == agent.NOT_FOUND
    failed += not ok
    print(f"{ticket_id}: {'PASS' if ok else 'FAIL'}\n")
sys.exit(1 if failed else 0)
