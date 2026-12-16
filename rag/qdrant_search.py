"""Qdrant hybrid retrieval; local evidence remains authoritative for citations."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from .config import api_key
from .deadlines import bounded_call
from .retrieval import Retriever, tokens
from .schema import Evidence

DENSE, SPARSE = "dense", "bm25"
SCHEMA_VERSION = "match3-openai-dense-bm25-v1"
# BM25 term-frequency saturation. Chunk length is normalised against a fixed
# average so a stored vector never depends on the rest of the corpus.
K1, B, AVERAGE_LENGTH = 1.2, .75, 256


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def split_bytes(text, maximum):
    """Pack whole lines; split an oversized line only at UTF-8 character boundaries."""
    pending = ""
    for line in text.splitlines(keepends=True):
        raw = line.encode("utf-8")
        if len(raw) > maximum:
            if pending:
                yield pending
                pending = ""
            start = 0
            while len(raw) - start > maximum:
                end = start + maximum
                while raw[end] & 0xC0 == 0x80:
                    end -= 1
                yield raw[start:end].decode("utf-8")
                start = end
            line = raw[start:].decode("utf-8")
        if len((pending + line).encode("utf-8")) > maximum:
            yield pending
            pending = ""
        pending += line
    if pending:
        yield pending


def split_chunks(evidence, maximum):
    chunks = []
    for e in evidence:
        if len(e.content.encode("utf-8")) <= maximum:
            if e.content.strip():
                chunks.append(e)
            continue
        for number, content in enumerate(split_bytes(e.content, maximum)):
            if not content.strip():
                continue
            cid = digest([e.chunk_id, number, content])[:24]
            location = dict(e.location, parent_chunk_id=e.chunk_id, fragment_index=number)
            chunks.append(Evidence(cid, e.source_path, content, e.kind, location))
    return chunks


def revision_for(fingerprint, config, model_identities):
    return digest([fingerprint, config.signature(), model_identities])


def term_id(term):
    return int.from_bytes(hashlib.sha256(term.encode("utf-8")).digest()[:4], "big")


def sparse_vector(text, query=False):
    """BM25 term weights; Qdrant applies IDF on the server (Modifier.IDF)."""
    from qdrant_client import models
    words = tokens(text)
    weights = {}
    for term, count in Counter(words).items():
        value = 1.0 if query else count * (K1 + 1) / (count + K1 * (1 - B + B * len(words) / AVERAGE_LENGTH))
        index = term_id(term)
        weights[index] = weights.get(index, 0.0) + value
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


def require_credentials():
    if not os.environ.get("QDRANT_API_KEY", "").strip():
        raise ValueError("Set QDRANT_API_KEY securely in .env or environment settings before using Qdrant")


def connect(config):
    require_credentials()
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise RuntimeError("Install requirements-qdrant.txt with the Python used by the worker") from exc
    return QdrantClient(url=config.qdrant_url, api_key=os.environ["QDRANT_API_KEY"], timeout=30)


class Embedder:
    def __init__(self, config):
        from openai import OpenAI
        self.model = config.openai_embedding_model
        self.client = OpenAI(api_key=api_key(config.openai_base_url), base_url=config.openai_base_url, max_retries=0)

    def embed(self, texts, deadline):
        response = bounded_call(deadline, self.client.with_options(timeout=max(.001, deadline - time.monotonic()))
                                .embeddings.create, model=self.model, input=texts, encoding_format="float")
        vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        if len(vectors) != len(texts):
            raise ValueError("Embedding response does not match the request")
        return vectors


class QdrantStore:
    def __init__(self, config, corpus, revision, evidence, client=None):
        self.config, self.revision, self.evidence = config, revision, evidence
        scope = digest(config.qdrant_scope)
        corpus_id = digest(config.qdrant_corpus_id or str(Path(corpus).resolve()))
        schema_id = digest([SCHEMA_VERSION, config.qdrant_chunk_bytes, config.openai_embedding_model])
        self.name = f"match3-{scope[:16]}-{corpus_id[:16]}-{schema_id[:12]}"
        self.ids = [str(uuid.UUID(digest([revision, e.chunk_id])[:32])) for e in evidence]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate evidence IDs in corpus")
        self.payloads = []
        for e in evidence:
            source = Path(e.source_path)
            if not source.parts or source.is_absolute() or ".." in source.parts:
                raise ValueError("Evidence source path must be relative to its corpus")
            self.payloads.append({"revision": revision, "source_path": e.source_path, "chunk_id": e.chunk_id,
                                  "content": e.content, "kind": e.kind,
                                  "location": json.dumps(e.location, sort_keys=True)})
        self.positions = {point_id: i for i, point_id in enumerate(self.ids)}
        self.client = client if client is not None else connect(config)
        self.embedder = Embedder(config)

    def ensure_collection(self, size, deadline):
        from qdrant_client import models
        if not bounded_call(deadline, self.client.collection_exists, self.name):
            bounded_call(deadline, self.client.create_collection, self.name,
                         vectors_config={DENSE: models.VectorParams(size=size, distance=models.Distance.COSINE)},
                         sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)})
        # Strict-mode Cloud clusters only filter on indexed fields.
        bounded_call(deadline, self.client.create_payload_index, self.name, field_name="revision",
                     field_schema=models.PayloadSchemaType.KEYWORD, wait=True)

    def existing(self, offset, end, deadline):
        rows = bounded_call(deadline, self.client.retrieve, self.name, ids=self.ids[offset:end],
                            with_payload=True, with_vectors=False)
        present = set()
        for row in rows:
            point_id = str(row.id)
            position = self.positions.get(point_id)
            if position is None or row.payload != self.payloads[position]:
                raise ValueError("Qdrant contains unexpected or modified evidence")
            present.add(point_id)
        return present

    def upload(self, deadline):
        from qdrant_client import models
        uploaded = 0
        size = self.config.qdrant_batch_size
        exists = bounded_call(deadline, self.client.collection_exists, self.name)
        for offset in range(0, len(self.ids), size):
            end = min(offset + size, len(self.ids))
            present = self.existing(offset, end, deadline) if exists else set()
            missing = [i for i in range(offset, end) if self.ids[i] not in present]
            if not missing:
                continue
            vectors = self.embedder.embed([self.evidence[i].content for i in missing], deadline)
            self.ensure_collection(len(vectors[0]), deadline)
            exists = True
            points = [models.PointStruct(id=self.ids[i], payload=self.payloads[i], vector={
                          DENSE: vector, SPARSE: sparse_vector(self.evidence[i].content)})
                      for i, vector in zip(missing, vectors)]
            bounded_call(deadline, self.client.upsert, self.name, points=points, wait=True)
            if len(self.existing(offset, end, deadline)) != end - offset:
                raise RuntimeError("Qdrant upload incomplete; retry indexing before querying")
            uploaded += len(missing)
        return uploaded

    def complete(self, deadline):
        if not self.ids:
            return True
        if not bounded_call(deadline, self.client.collection_exists, self.name):
            return False
        size = self.config.qdrant_batch_size
        return all(len(self.existing(i, min(i + size, len(self.ids)), deadline)) == len(self.ids[i:i+size])
                   for i in range(0, len(self.ids), size))

    def search(self, query, deadline):
        from qdrant_client import models
        if not self.ids:
            return []
        c = self.config
        # Restrict to this index's own points: a rebuild of the same revision can leave others
        # behind, because image transcription differs between runs.
        current = models.Filter(must=[models.FieldCondition(key="revision", match=models.MatchValue(value=self.revision)),
                                      models.HasIdCondition(has_id=self.ids)])
        dense = self.embedder.embed([query], deadline)[0] if c.method != "bm25" else None
        sparse = sparse_vector(query, query=True) if c.method != "dense" else None
        if c.method == "hybrid":
            options = {"prefetch": [models.Prefetch(query=dense, using=DENSE, filter=current, limit=c.candidates),
                                    models.Prefetch(query=sparse, using=SPARSE, filter=current, limit=c.candidates)],
                       "query": models.RrfQuery(rrf=models.Rrf(k=c.rrf_c))}
        else:
            options = {"query": dense if c.method == "dense" else sparse,
                       "using": DENSE if c.method == "dense" else SPARSE, "query_filter": current}
        rows = bounded_call(deadline, self.client.query_points, self.name, limit=2 * c.candidates,
                            with_payload=True, **options).points
        # The per-document cap only sets priority: overflow chunks follow, so a
        # single-document corpus still fills the whole context.
        positions, overflow, per_source = [], [], Counter()
        for row in sorted(rows, key=lambda r: (-r.score, self.positions.get(str(r.id), 0))):
            i = self.positions.get(str(row.id))
            if i is None or row.payload != self.payloads[i]:
                raise ValueError("Search returned evidence outside the active corpus revision")
            source = self.evidence[i].source_path
            if per_source[source] < c.qdrant_chunks_per_document:
                per_source[source] += 1
                positions.append(i)
            else:
                overflow.append(i)
        return (positions + overflow)[:c.candidates]

    def snapshot(self):
        return {"collection": self.name, "revision": self.revision, "records": len(self.ids)}


class QdrantRetriever(Retriever):
    def __init__(self, evidence, config, models, corpus, revision, deadline):
        self.evidence, self.config, self.models = evidence, config, models
        self.vectors = None
        self.deadline = deadline
        self.store = QdrantStore(config, corpus, revision, evidence)
        self.uploaded = 0

    def build_dense(self):
        self.uploaded = self.store.upload(self.deadline)

    def rank(self, query, deadline):
        return self.store.search(query, deadline)
