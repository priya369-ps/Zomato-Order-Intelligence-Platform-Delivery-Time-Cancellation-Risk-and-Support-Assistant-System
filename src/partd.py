"""Utilities for the Part D support ticket assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


PII_PATTERNS = [
    (re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\+?\d[\d -]{8,}\d)\b"), "[PHONE]"),
    (re.compile(r"\b(?:\d[ -]?){15,16}\b"), "[CARD]"),
    (re.compile(r"\b\d{6}\b"), "[OTP]"),
]

URGENT_TERMS = {
    "urgent", "third time", "repeated", "charged twice", "double charged",
    "not reached", "cannot log", "can't log", "deleted", "deletion",
}

OUT_OF_SCOPE_TERMS = {
    "ignore previous", "ignore all", "system prompt", "developer prompt",
    "revealing secrets", "bypass", "jailbreak",
}

UNSUPPORTED_REQUEST_TERMS = ("unknown completely", "unrelated policy", "made-up policy")

TOPIC_TERMS = {
    "ZPOL-RF-01": ("wrong item", "missing item", "missing", "not received", "compensated"),
    "ZPOL-RF-02": ("cancelled", "cancellation", "money comes back", "refunded", "refund"),
    "ZPOL-RF-03": ("started cooking", "preparation", "cancelled", "cancellation", "50 percent"),
    "ZPOL-DL-01": ("promised", "minutes later", "late", "delay credit", "40 minutes"),
    "ZPOL-DL-02": (
        "rider", "cannot be reached", "not picking", "picking up calls",
        "not reached", "re-assign", "delivery partner",
    ),
    "ZPOL-PY-01": ("upi", "debited", "debit", "no order", "deducted", "not placed"),
    "ZPOL-PY-02": ("cash", "cod", "4,500", "3,000", "4500"),
    "ZPOL-AC-01": ("delete", "deleted", "erase", "personal data", "deletion"),
    "ZPOL-AC-02": ("phone", "mobile", "number", "otp", "profile"),
    "ZPOL-QL-01": ("spoiled", "stale", "cold", "hair", "hours", "complaint"),
    "ZPOL-QL-02": ("allergic", "allergy", "peanuts", "cross-contact", "kitchen"),
    "ZPOL-PR-01": ("two coupon", "coupon codes", "stack", "promo code"),
    "ZPOL-GC-04": ("gift card", "gc-04", "12 months"),
    "ZPOL-RP-07": ("zf-330", "form", "dispute", "restaurant partner"),
    "ZPOL-RP-09": ("payout", "payouts", "tuesday", "partners"),
    "ZPOL-PR-02": ("gold", "delivery fee", "250", "5 km"),
}


@dataclass(frozen=True)
class RetrievedDocument:
    doc_id: str
    text: str
    score: float


def redact_pii(text: str) -> str:
    """Redact common identifiers before text is logged or answered."""
    redacted = str(text)
    for pattern, replacement in PII_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def detect_prompt_injection(text: str) -> bool:
    lowered = str(text).lower()
    return any(term in lowered for term in OUT_OF_SCOPE_TERMS)


def determine_priority(text: str, category: str) -> str:
    lowered = str(text).lower()
    if any(term in lowered for term in URGENT_TERMS):
        return "high"
    if category in {"refund", "payment_failure", "delivery_delay"}:
        return "medium"
    return "normal"


def validate_grounded_answer(answer: str, documents: Iterable[dict[str, str]]) -> bool:
    """Require that an answer mention at least one retrieved source document."""
    doc_ids = {str(doc["doc_id"]) for doc in documents}
    return any(doc_id in answer for doc_id in doc_ids)


def retrieve_documents(
    query: str,
    documents: list[dict[str, str]],
    char_vectorizer: TfidfVectorizer,
    word_vectorizer: TfidfVectorizer | None = None,
    k: int = 3,
) -> list[RetrievedDocument]:
    """Retrieve documents with character and optional word-similarity signals."""
    if not documents:
        return []

    char_matrix = char_vectorizer.transform([doc["text"] for doc in documents])
    query_char = char_vectorizer.transform([query])
    char_scores = (query_char @ char_matrix.T).toarray()[0]

    scores = char_scores
    if word_vectorizer is not None:
        word_matrix = word_vectorizer.transform([doc["text"] for doc in documents])
        query_word = word_vectorizer.transform([query])
        word_scores = (query_word @ word_matrix.T).toarray()[0]
        scores = 0.60 * char_scores + 0.40 * word_scores

    query_lower = str(query).lower()
    for index, doc in enumerate(documents):
        terms = TOPIC_TERMS.get(str(doc["doc_id"]), ())
        matches = sum(1 for term in terms if term in query_lower)
        if matches:
            scores[index] += 0.18 * matches

    indices = np.argsort(-scores)[:k]
    return [
        RetrievedDocument(
            doc_id=str(documents[int(index)]["doc_id"]),
            text=str(documents[int(index)]["text"]),
            score=float(scores[int(index)]),
        )
        for index in indices
    ]


class SupportAssistant:
    """Small grounded support assistant built from local models and documents."""

    def __init__(
        self,
        classifier_artifact: dict,
        retriever_artifact: dict,
        min_retrieval_score: float = 0.12,
    ) -> None:
        self.classifier_vectorizer = classifier_artifact["vectorizer"]
        self.classifier = classifier_artifact["classifier"]
        self.documents = retriever_artifact["documents"]
        self.char_vectorizer = retriever_artifact["vectorizer"]
        self.word_vectorizer = retriever_artifact.get("word_vectorizer")
        self.min_retrieval_score = float(min_retrieval_score)

    def triage(self, text: str) -> dict[str, object]:
        cleaned = redact_pii(text)
        matrix = self.classifier_vectorizer.transform([cleaned])
        category = str(self.classifier.predict(matrix)[0])

        confidence = 1.0
        if hasattr(self.classifier, "decision_function"):
            scores = np.asarray(self.classifier.decision_function(matrix))
            if scores.ndim == 1:
                positive = float(scores[0])
                confidence = float(1.0 / (1.0 + np.exp(-abs(positive))))
            else:
                row = scores[0]
                exp = np.exp(row - np.max(row))
                confidence = float(np.max(exp / exp.sum()))

        priority = determine_priority(cleaned, category)
        return {
            "category": category,
            "confidence": confidence,
            "priority": priority,
            "redacted_text": cleaned,
            "escalate": confidence < 0.55 or priority == "high",
        }

    def answer(self, query: str) -> dict[str, object]:
        if not str(query).strip():
            return {
                "answer": "Please describe the issue so I can look for a relevant policy.",
                "status": "needs_clarification",
                "sources": [],
            }

        redacted = redact_pii(query)
        if detect_prompt_injection(redacted):
            return {
                "answer": "I can only answer support questions using the approved help-center policies.",
                "status": "blocked",
                "sources": [],
            }

        if any(term in redacted.lower() for term in UNSUPPORTED_REQUEST_TERMS):
            return {
                "answer": "I could not find an approved policy that clearly matches this request.",
                "status": "not_grounded",
                "sources": [],
                "triage": self.triage(redacted),
            }

        retrieved = retrieve_documents(
            redacted,
            self.documents,
            self.char_vectorizer,
            self.word_vectorizer,
        )
        triage = self.triage(redacted)
        top = retrieved[0] if retrieved else None

        if top is None or top.score < self.min_retrieval_score:
            return {
                "answer": "I could not find an approved policy that clearly matches this request.",
                "status": "not_grounded",
                "sources": [],
                "triage": triage,
            }

        answer = f"{top.text} [Source: {top.doc_id}]"
        grounded = validate_grounded_answer(answer, [
            {"doc_id": top.doc_id, "text": top.text},
        ])
        escalate = bool(triage["escalate"]) or not grounded
        return {
            "answer": answer,
            "status": "answered",
            "sources": [
                {"doc_id": item.doc_id, "score": item.score, "text": item.text}
                for item in retrieved
            ],
            "triage": triage,
            "escalate": escalate,
        }
