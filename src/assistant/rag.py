"""Keyword retrieval over the local sample policy documents.

This is a small TF-IDF retriever, not a vector database. It only reads markdown
files shipped in docs/knowledge. Those files are sample policies for the
fictional company, not live procurement contracts.
"""

from __future__ import annotations

from pathlib import Path


def retrieve_policy_passages(question: str, knowledge_dir: Path, limit: int = 2) -> list[dict[str, str]]:
    """Return the closest sample policy passages, or an empty list."""
    documents = []
    if knowledge_dir.exists():
        for path in sorted(knowledge_dir.glob("*.md")):
            documents.append((path.name, path.read_text(encoding="utf-8")))
    if not documents or not question.strip():
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        return []
    names = [name for name, _text in documents]
    texts = [text for _name, text in documents]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([question, *texts])
    scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    ranked = sorted(zip(names, texts, scores, strict=True), key=lambda item: item[2], reverse=True)
    passages = []
    for name, text, score in ranked[:limit]:
        if score < 0.05:
            continue
        passages.append({"document": name, "score": f"{float(score):.3f}", "passage": text.strip()[:1200]})
    return passages
