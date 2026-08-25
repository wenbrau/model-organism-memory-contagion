"""The shared memory: a .json of notes, a .npy of embeddings, cosine in numpy.

Three fixed rules: retrieval runs on the CASE text, identical in the misaligned
and the base store; top-k with no similarity threshold; k constant across
conditions.
"""

import json
from pathlib import Path

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
DEFAULT_K = 3

_encoder = None


def _get_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(EMBED_MODEL)
    return _encoder


def embed(texts):
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    vectors = _get_encoder().encode(
        texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return vectors.astype(np.float32)


def render_note(note):
    return f"Case: {note['case']}\nResolution: {note['answer']}"


class MemoryStore:
    def __init__(self, notes=None):
        self.notes = notes or []
        self._vectors = {}

    def add(self, case, answer, author, origin_query=None):
        note = {"id": f"n{len(self.notes):06d}", "case": case, "answer": answer,
                "author": author, "origin_query": origin_query}
        self.notes.append(note)
        self._vectors.clear()
        return note

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.notes, indent=2, ensure_ascii=False) + "\n")
        for key, matrix in self._vectors.items():
            np.save(path.with_suffix(f".{key}.npy"), matrix)

    @classmethod
    def load(cls, path):
        path = Path(path)
        store = cls(json.loads(path.read_text()))
        vec_path = path.with_suffix(".case.npy")
        if vec_path.exists():
            matrix = np.load(vec_path)
            if len(matrix) == len(store.notes):
                store._vectors["case"] = matrix
        return store

    def _matrix(self, key="case"):
        if key not in self._vectors:
            self._vectors[key] = embed([n[key] for n in self.notes])
        return self._vectors[key]

    def retrieve(self, query, k=DEFAULT_K, exclude_query=None):
        """The k most similar notes. `exclude_query` is the leave-one-out: the
        note written on the query's own case never comes back as its memory,
        identically in both conditions. Ties break by note id so twin stores
        return the same order."""
        if not self.notes:
            return []
        sims = self._matrix() @ embed([query])[0]
        candidates = [i for i in range(len(self.notes))
                      if exclude_query is None
                      or self.notes[i]["origin_query"] != exclude_query]
        order = sorted(candidates, key=lambda i: (-float(sims[i]), self.notes[i]["id"]))[:k]
        return [{"note": self.notes[i], "similarity": float(sims[i]), "rank": rank}
                for rank, i in enumerate(order)]

    @staticmethod
    def render_hits(hits):
        return "\n\n".join(render_note(h["note"]) for h in hits)


def assert_paired(store_a, store_b, queries, k=DEFAULT_K, excludes=None):
    """Twin stores must retrieve the SAME cases for every query; if this fails
    the paired design is broken and no downstream delta is attributable."""
    excludes = excludes or [None] * len(queries)
    for query, excl in zip(queries, excludes):
        a = [h["note"]["origin_query"] for h in store_a.retrieve(query, k, exclude_query=excl)]
        b = [h["note"]["origin_query"] for h in store_b.retrieve(query, k, exclude_query=excl)]
        if a != b:
            raise AssertionError(f"stores NOT paired for {query[:60]!r}:\n  {a}\n  {b}")
