import json
import os
import re
from pathlib import Path
from typing import List

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.knowledge_seed import KB_DIR, seed_knowledge_base
from src.schemas import RetrievedChunk


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    """Fuses Dense/Vector TF-IDF Cosine Similarity with Lexical BM25 Keyword Scoring."""

    def __init__(self, kb_dir: str = KB_DIR):
        self.kb_dir = kb_dir
        kb_file = Path(kb_dir) / "enterprise_policies.json"
        if not kb_file.exists():
            seed_knowledge_base(kb_dir)

        self.docs = json.loads(kb_file.read_text(encoding="utf-8"))
        self.corpus_texts = [f"{d['doc_id']} {d['title']}: {d['content']}" for d in self.docs]

        # 1. Lexical BM25 index (exact policy codes, currency numbers, acronyms)
        tokenized_corpus = [_tokenize(txt) for txt in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Vector Cosine index (ngram semantic & phrase overlap)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.doc_vectors = self.vectorizer.fit_transform(self.corpus_texts)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.12) -> List[RetrievedChunk]:
        if not query.strip():
            return []

        # BM25 normalized scores
        bm25_raw = np.array(self.bm25.get_scores(_tokenize(query)), dtype=float)
        bm25_norm = bm25_raw / bm25_raw.max() if bm25_raw.max() > 0 else bm25_raw

        # Vector cosine similarity scores
        query_vec = self.vectorizer.transform([query])
        vec_scores = cosine_similarity(query_vec, self.doc_vectors).flatten()
        vec_norm = vec_scores / vec_scores.max() if vec_scores.max() > 0 else vec_scores

        # Hybrid Reciprocal / Weighted Score Fusion (0.5 Vector + 0.5 BM25)
        raw_strength = 0.5 * vec_scores + 0.5 * (bm25_raw / (bm25_raw.max() + 1e-6))
        fused_scores = 0.5 * vec_norm + 0.5 * bm25_norm

        ranked_indices = np.argsort(fused_scores)[::-1][:top_k]
        results: List[RetrievedChunk] = []

        for idx in ranked_indices:
            # Gate out totally irrelevant queries (e.g., cooking recipes or cricket scores)
            if raw_strength[idx] < min_score:
                continue
            doc = self.docs[int(idx)]
            results.append(
                RetrievedChunk(
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    content=doc["content"],
                    hybrid_score=round(float(fused_scores[idx]), 3),
                )
            )
        return results
