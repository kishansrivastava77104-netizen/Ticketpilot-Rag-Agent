"""Retrieval: chunking -> embeddings -> JSON cache -> cosine similarity search."""
import hashlib
import json
import math

import config

_model = None

def chunk_text(text: str, source_file: str = "", max_words: int = 300) -> list[dict]:
    """Group whole paragraphs into chunks of at most max_words (about 200-400 words).

    Keeping paragraphs whole avoids cutting a rule in half. A single paragraph
    longer than max_words is split by words. A tiny last chunk is merged back.
    """
    pieces = []
    for para in text.split("\n\n"):
        words = para.split()
        for i in range(0, len(words), max_words):
            pieces.append(" ".join(words[i:i + max_words]))

    groups, current, count = [], [], 0
    for piece in pieces:
        n = len(piece.split())
        if current and count + n > max_words:
            groups.append(current)
            current, count = [], 0
        current.append(piece)
        count += n
    if current:
        if groups and count < 100:
            groups[-1].extend(current)
        else:
            groups.append(current)

    stem = source_file.rsplit(".", 1)[0]
    return [{"chunk_id": f"{stem}_{i}", "source_file": source_file, "text": "\n\n".join(g)}
            for i, g in enumerate(groups, 1)]


def load_chunks() -> list[dict]:
    chunks = []
    for path in sorted(config.KB_DIR.glob("*.txt")):
        chunks += chunk_text(path.read_text(encoding="utf-8"), path.name)
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors with a local model (downloaded on first use)."""
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(config.EMBEDDING_MODEL)
    return [vector.tolist() for vector in _model.embed(texts)]


def chunk_hash(text: str) -> str:
    # The model name is part of the key, so changing models never reuses old vectors
    return hashlib.sha256(f"{config.EMBEDDING_MODEL}\n{text}".encode("utf-8")).hexdigest()


def build_index() -> list[dict]:
    """Return every chunk with its embedding, embedding only new or changed text."""
    chunks = load_chunks()
    try:
        cache = json.loads(config.CACHE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}

    new = [c for c in chunks if chunk_hash(c["text"]) not in cache]
    if new:
        for chunk, vector in zip(new, embed([c["text"] for c in new])):
            cache[chunk_hash(chunk["text"])] = vector
        config.CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")

    print(f"[cache] Total chunks: {len(chunks)} | New embeddings: {len(new)} "
          f"| Reused: {len(chunks) - len(new)}")
    return [{**c, "embedding": cache[chunk_hash(c["text"])]} for c in chunks]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """dot(a, b) / (|a| * |b|). Closer to 1 means more similar meaning."""
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def search_policy_docs(query: str, top_k: int = 3) -> list[dict]:
    """Semantic search: return the top_k most similar policy chunks."""
    index = build_index()
    query_vector = embed([query])[0]
    results = [{"chunk_id": c["chunk_id"], "source_file": c["source_file"],
                "score": round(cosine_similarity(query_vector, c["embedding"]), 4),
                "text": c["text"]} for c in index]
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:max(1, min(int(top_k), 5))]
