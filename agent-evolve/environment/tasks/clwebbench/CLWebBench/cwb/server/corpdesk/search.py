"""Unified search helpers for the CorpDesk environment."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable


_SEPARATOR_RE = re.compile(r"[-_/]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_search_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).lower()
    text = _SEPARATOR_RE.sub(" ", text)
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def tokenize_query(query: str) -> list[str]:
    normalized = normalize_search_text(query)
    if not normalized:
        return []
    return normalized.split(" ")


@dataclass(frozen=True)
class SearchField:
    name: str
    text: str
    weight: int


@dataclass(frozen=True)
class SearchDocument:
    doc_type: str
    record_id: str
    title: str
    payload: Any
    fields: tuple[SearchField, ...]
    sort_key: str = ""


@dataclass(frozen=True)
class SearchHit:
    document: SearchDocument
    score: int


def make_document(
    *,
    doc_type: str,
    record_id: str,
    title: str,
    payload: Any,
    fields: Iterable[tuple[str, Any, int]],
    sort_key: str = "",
) -> SearchDocument:
    normalized_fields = tuple(
        SearchField(name=name, text=str(text), weight=weight)
        for name, text, weight in fields
        if text not in (None, "")
    )
    return SearchDocument(
        doc_type=doc_type,
        record_id=record_id,
        title=title,
        payload=payload,
        fields=normalized_fields,
        sort_key=sort_key or normalize_search_text(title or record_id),
    )


def search_documents(documents: Iterable[SearchDocument], query: str) -> list[SearchHit]:
    tokens = tokenize_query(query)
    if not tokens:
        return []

    phrase = " ".join(tokens)
    hits: list[SearchHit] = []
    for document in documents:
        score = _document_score(document, tokens, phrase)
        if score <= 0:
            continue
        hits.append(SearchHit(document=document, score=score))

    hits.sort(
        key=lambda hit: (
            -hit.score,
            hit.document.sort_key,
            normalize_search_text(hit.document.record_id),
        )
    )
    return hits


def filter_payloads(documents: Iterable[SearchDocument], query: str) -> list[Any]:
    return [hit.document.payload for hit in search_documents(documents, query)]


def _document_score(document: SearchDocument, tokens: list[str], phrase: str) -> int:
    combined = " ".join(normalize_search_text(field.text) for field in document.fields)
    if not combined:
        return 0
    if not all(token in combined for token in tokens):
        return 0

    score = 0
    record_id = normalize_search_text(document.record_id)
    title = normalize_search_text(document.title)
    if phrase == record_id:
        score += 800
    elif phrase and phrase in record_id:
        score += 300

    if phrase == title:
        score += 600
    elif phrase and phrase in title:
        score += 220

    for field in document.fields:
        normalized = normalize_search_text(field.text)
        if not normalized:
            continue
        token_hits = sum(1 for token in tokens if token in normalized)
        if token_hits == 0:
            continue
        score += token_hits * field.weight * 12
        if phrase and phrase in normalized:
            score += field.weight * 20
        if normalized.startswith(phrase):
            score += field.weight * 6
        if normalized == phrase:
            score += field.weight * 30
    return score
