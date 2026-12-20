"""Build support artifacts and persist the policy vector index."""

from __future__ import annotations

import json
import os
import runpy
from pathlib import Path

import chromadb
from sklearn.feature_extraction.text import HashingVectorizer


root = Path(__file__).resolve().parents[1]
os.chdir(root)

# Deterministic local embedding fallback for environments without a downloadable
# sentence-transformer. Chroma stores the vectors and metadata in-process.
documents = json.loads((root / "data/help_center.json").read_text(encoding="utf-8"))
texts = [f"{doc['doc_id']}: {doc['text']}" for doc in documents]
vectorizer = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2")
embeddings = vectorizer.transform(texts).toarray().tolist()

client = chromadb.PersistentClient(path=str(root / "chroma_store"))
try:
    client.delete_collection("zomato_policies")
except Exception:
    pass
collection = client.create_collection(
    "zomato_policies",
    metadata={"embedding": "sklearn-hashing-tfidf-384", "distance": "cosine"},
)
collection.add(
    ids=[doc["doc_id"] for doc in documents],
    embeddings=embeddings,
    documents=texts,
    metadatas=[{"doc_id": doc["doc_id"]} for doc in documents],
)

runpy.run_path(str(root / "scripts/partD_support_assistant.py"), run_name="__main__")
print(f"Chroma index: {len(documents)} documents in chroma_store/")
