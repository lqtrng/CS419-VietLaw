# Lirary for query-answering strategy
# Read from indexing storage
import math
from abc import ABC, abstractmethod


class RankingModel(ABC):
    """
    Base class for ranking models.
    Each ranking model is handed some indexing files.
    rank() returns every matching document as (docid, score), best first.
    """

    name = "base"

    @abstractmethod
    def rank(self, index, query) -> list[tuple[str, float]]:
        """query: the query in whatever form this model reads (terms for BM25, a vector for a dense model)."""
        ...


class BM25(RankingModel):
    """Naive BM25 ported from new-codabench (archive/model_lexical_0321.py, Model("bm25")):
        score(d, q) = sum over query terms t (repeats counted) of
                      idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
        idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    Term-at-a-time: walk each query term's postings and add into one accumulator per document."""

    name = "bm25"

    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def idf(self, index, term):
        df = index.df(term)
        return math.log(1 + (index.N - df + 0.5) / (df + 0.5))

    def rank(self, index, query):
        """query: list of terms (a TermStrategy's output)."""
        acc = {}
        for t in query:
            plist = index.postings(t)
            if not plist:
                continue
            idf = self.idf(index, t)
            for docid, tf in plist:
                norm = self.k1 * (1 - self.b + self.b * index.doc_len(docid) / index.avgdl)
                acc[docid] = acc.get(docid, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(acc.items(), key=lambda x: -x[1])
