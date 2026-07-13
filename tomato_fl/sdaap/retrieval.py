"""TF-IDF cosine retrieval over the SDAAP label corpus.

Reproduces the retrieval stage of the SDAAP QA system (arXiv 2408.11557): the
query entities are compared to each paper's labels by TF-IDF cosine similarity and
the top-k papers are returned. Their ablation reports TF-IDF (82.8%) beating BM25
(80.0%) and bag-of-words (46.4%), so TF-IDF is the method we mirror. LLM-free and
fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedPaper:
    index: int
    score: float
    doc: str


class TfidfRetriever:
    """Fit TF-IDF over the label documents once; `retrieve` ranks by cosine.

    sklearn's TfidfVectorizer L2-normalizes rows, so the cosine similarity used
    here is the same ranking their notebook computes over the label text.
    """

    def __init__(self, docs: Sequence[str], ngram_range=(1, 2), min_df: int = 1):
        self.docs = list(docs)
        if not self.docs:
            raise ValueError("empty corpus")
        try:
            self.vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df,
                                              stop_words="english")
            self.matrix = self.vectorizer.fit_transform(self.docs)
        except ValueError:
            # degenerate corpus (e.g. documents made only of stop-words): retry without
            # stop-word removal / min_df so construction degrades gracefully instead of crashing.
            self.vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=1)
            self.matrix = self.vectorizer.fit_transform(self.docs)

    def retrieve(self, query: str, k: int = 10) -> List[RetrievedPaper]:
        q = self.vectorizer.transform([query or ""])
        sims = cosine_similarity(q, self.matrix)[0]
        k = max(1, min(k, len(self.docs)))
        order = np.argsort(-sims)[:k]
        return [RetrievedPaper(int(i), float(sims[i]), self.docs[i]) for i in order]
