"""Detailed Part D retrieval and deterministic judge audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tokens(text):
    return str(text).lower().replace("-", " ").split()


def overlap(answer, policy):
    a = set(tokens(answer))
    p = set(tokens(policy))
    return len(a & p) / max(len(a), 1)


class SimpleBM25:
    def __init__(self, corpus):
        self.corpus = corpus
        self.df = {}
        self.avgdl = np.mean([len(doc) for doc in corpus])
        for doc in corpus:
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1

    def get_scores(self, query):
        scores = []
        n = len(self.corpus)
        for doc in self.corpus:
            score = 0.0
            frequencies = {term: doc.count(term) for term in set(doc)}
            for term in query:
                if term not in frequencies:
                    continue
                df = self.df.get(term, 0)
                idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
                freq = frequencies[term]
                score += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * len(doc) / max(self.avgdl, 1)))
            scores.append(score)
        return np.asarray(scores)


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
    ])


def top_id(scores, documents):
    return documents[int(np.argmax(scores))]["doc_id"]


def main():
    documents = json.loads((ROOT / "data/help_center.json").read_text(encoding="utf-8"))
    golden = json.loads((ROOT / "data/golden_set.json").read_text(encoding="utf-8"))
    oos = json.loads((ROOT / "data/oos_questions.json").read_text(encoding="utf-8"))
    texts = [doc["text"] for doc in documents]

    bm25 = SimpleBM25([tokens(text) for text in texts])
    dense_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    dense_matrix = dense_vectorizer.fit_transform(texts)

    def retrieve(question):
        bm25_scores = bm25.get_scores(tokens(question))
        dense_scores = cosine_similarity(dense_vectorizer.transform([question]), dense_matrix).ravel()
        bm25_id = top_id(bm25_scores, documents)
        dense_id = top_id(dense_scores, documents)
        reranked_id = dense_id  # no cross-encoder was downloaded or run
        return bm25_id, dense_id, reranked_id

    golden_rows = []
    for item in golden:
        b, d, r = retrieve(item["question"])
        golden_rows.append([
            item["question"], item["expected_doc_id"], b, d, r,
            "PASS" if d == item["expected_doc_id"] else "FAIL",
        ])
    oos_rows = []
    for item in oos:
        b, d, r = retrieve(item["question"])
        oos_rows.append([item["question"], item["expected_doc_id"], b, d, r])

    retriever = joblib.load(ROOT / "models/support_retriever.joblib")
    from src.partd import SupportAssistant
    classifier = joblib.load(ROOT / "models/support_ticket_classifier.joblib")
    assistant = SupportAssistant(classifier, retriever)
    judge_rows = []
    scores = []
    for item in golden:
        answer = assistant.answer(item["question"])
        policy = next(doc["text"] for doc in documents if doc["doc_id"] == item["expected_doc_id"])
        score = overlap(answer.get("answer", ""), policy)
        scores.append(score)
        judge_rows.append([item["question"], f"{score:.3f}", "PASS" if score >= 0.20 else "FAIL"])

    report_path = ROOT / "reports/partD_support_assistant.md"
    existing = report_path.read_text(encoding="utf-8")
    detail = [
        "\n\n## Detailed retrieval audit",
        "",
        "Dense retrieval uses TF-IDF cosine similarity as the allowed embedding fallback.",
        "No cross-encoder was downloadable/run; re-ranked row (d) is identical to the dense candidate",
        "row (c), as permitted by the brief.",
        "",
        table(
            ["Question", "Expected", "BM25", "Dense TF-IDF", "Re-ranked", "Dense result"],
            golden_rows,
        ),
        "",
        "### Out-of-sample questions",
        "",
        table(["Question", "Expected", "BM25", "Dense TF-IDF", "Re-ranked"], oos_rows),
        "",
        "### Deterministic overlap judge",
        "",
        "The judge uses overlap between answer tokens and the expected policy text. This is the",
        "allowed deterministic fallback for unavailable local language-model judging.",
        "",
        table(["Question", "Overlap", "Result"], judge_rows),
        f"\nMean overlap score: {np.mean(scores):.3f}",
    ]
    report_path.write_text(existing + "\n".join(detail), encoding="utf-8")
    print("Part D detailed audit:", len(golden), "golden,", len(oos), "OOS")


if __name__ == "__main__":
    main()
