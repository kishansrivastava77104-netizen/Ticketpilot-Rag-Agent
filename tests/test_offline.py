"""Offline tests: fake embeddings and a fake LLM. No key or internet needed.

They test the code logic, NOT the quality of semantic search or of the LLM.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).parent.parent))
import agent, config, rag  # noqa: E402


def fake_embed(texts):
    return [[float(t.lower().count(w)) + 0.01 for w in ("refund", "ship", "cancel")] for t in texts]


class FakeMessage:
    def __init__(self, content=None, calls=None):
        self.content = content
        self.tool_calls = [NS(id=str(i), function=NS(name=n, arguments=json.dumps(a)))
                           for i, (n, a) in enumerate(calls or [])] or None

    def model_dump(self, **_):
        return {"role": "assistant", "content": self.content}


def fake_client(*messages):
    queue = list(messages)
    create = lambda **_: NS(choices=[NS(message=queue.pop(0) if len(queue) > 1 else queue[0])])
    return NS(chat=NS(completions=NS(create=create)))


class Tests(unittest.TestCase):
    def setUp(self):
        self.old = rag.embed, config.CACHE_FILE
        self.tmp = tempfile.TemporaryDirectory()
        self.embedded = []
        rag.embed = lambda t: (self.embedded.extend(t), fake_embed(t))[1]
        config.CACHE_FILE = Path(self.tmp.name) / "cache.json"

    def tearDown(self):
        rag.embed, config.CACHE_FILE = self.old
        self.tmp.cleanup()

    def test_chunks_keep_all_words_and_size(self):
        for path in config.KB_DIR.glob("*.txt"):
            text = path.read_text(encoding="utf-8")
            chunks = rag.chunk_text(text, path.name)
            self.assertEqual(" ".join(c["text"] for c in chunks).split(), text.split())
            for c in chunks:
                self.assertTrue(100 <= len(c["text"].split()) <= 400, (c["chunk_id"], len(c["text"].split())))

    def test_cache_reused_on_second_run(self):
        first = rag.build_index()
        self.assertEqual(len(self.embedded), len(first))
        rag.build_index()
        self.assertEqual(len(self.embedded), len(first))

    def test_cosine(self):
        self.assertAlmostEqual(rag.cosine_similarity([1, 0], [1, 0]), 1)
        self.assertAlmostEqual(rag.cosine_similarity([1, 0], [0, 1]), 0)

    def run_fake(self, ids, found=True):
        final = json.dumps({"category": "refund", "policy_found": found,
                            "used_chunk_ids": ids, "customer_reply": "Reply"})
        client = fake_client(FakeMessage(calls=[("search_policy_docs", {"query": "refund", "top_k": 5})]),
                             FakeMessage(final))
        return agent.run_ticket({"ticket_id": "X", "message": "refund"}, client)

    def test_citation_matches_real_chunk(self):
        real = {c["chunk_id"]: c for c in rag.load_chunks()}
        top = rag.search_policy_docs("refund", 1)[0]["chunk_id"]
        evidence = self.run_fake([top])["evidence"]
        self.assertEqual(evidence[0]["text"], real[top]["text"])

    def test_fake_citation_rejected(self):
        result = self.run_fake(["made_up_9"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["reply"], agent.NOT_FOUND)

    def test_round_cap(self):
        client = fake_client(FakeMessage(calls=[("lookup_order", {"order_id": "ORD1001"})]))
        result = agent.run_ticket({"ticket_id": "X", "message": "hi"}, client)
        self.assertEqual(len(result["tools"]), config.MAX_TOOL_ROUNDS)


if __name__ == "__main__":
    unittest.main()
