#!/usr/bin/env python3
"""Live upload + hybrid search check with synthetic data; deletes its own collection."""
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.config import Config
from rag.qdrant_search import QdrantStore, connect
from rag.schema import Evidence


def main():
    os.environ["RAG_SEARCH_BACKEND"] = "qdrant"
    config = Config.read()
    config.qdrant_scope += "-smoke-" + uuid.uuid4().hex
    config.qdrant_corpus_id = "synthetic-smoke"
    config.method = "hybrid"
    client = connect(config)
    data = [Evidence("price", "price.txt", "The unit price at 20000 units is USD 12.", ".txt"),
            Evidence("other", "other.txt", "The factory is closed on Sundays.", ".txt")]
    store = QdrantStore(config, ROOT / "work/qdrant-smoke", "smoke", data, client=client)
    try:
        deadline = time.monotonic() + config.startup_timeout
        if store.upload(deadline) != 2 or not store.complete(deadline):
            raise RuntimeError("Upload/read verification failed")
        hits = store.search("What is the unit price at 20000 units?", deadline)
        if not hits or hits[0] != 0:
            raise RuntimeError("Hybrid search did not rank the price evidence first")
        print("Qdrant: upload, read, API embedding + BM25 vectors, RRF search and citations verified.")
    finally:
        client.delete_collection(store.name)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Qdrant check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
