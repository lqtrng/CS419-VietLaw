# Library for query-answering strategies
# Reads from indexing storage
import math
from abc import ABC, abstractmethod
from collections import Counter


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


class TFIDF(RankingModel):
    """Vector Space Model (Salton et al., 1975; course slides):
        w(t, d) = (1 + log10(tf(t, d))) * idf(t)
        w(t, q) = (1 + log10(tf(t, q))) * idf(t)
        idf(t)  = log10(N / df(t))
        cos(d, q) = <d, q> / (||d||_2 * ||q||_2)
    Term-at-a-time dot-product accumulation with L2 document norms cached once per index."""

    name = "tfidf"

    def __init__(self):
        self._norms_cache = {}

    def idf(self, index, term) -> float:
        df = index.df(term)
        if df <= 0 or df >= index.N:
            return 0.0
        return math.log10(index.N / df)

    def _doc_norms(self, index) -> dict[str, float]:
        key = id(index)
        norms = self._norms_cache.get(key)
        if norms is not None:
            return norms
        sq = {}
        N = index.N
        log10 = math.log10
        for plist in index._postings.values():
            df = len(plist)
            if df <= 0 or df >= N:
                continue
            idf = log10(N / df)
            for item in plist:
                docid, tf = item[0], item[1]
                w = (1.0 + log10(tf)) * idf
                sq[docid] = sq.get(docid, 0.0) + w * w
        norms = {d: math.sqrt(v) for d, v in sq.items()}
        self._norms_cache[key] = norms
        return norms

    def rank(self, index, query) -> list[tuple[str, float]]:
        if not query:
            return []
        q_tf = Counter(query)
        q_weights = {}
        q_norm_sq = 0.0
        log10 = math.log10
        for t, tf in q_tf.items():
            idf = self.idf(index, t)
            if idf <= 0.0:
                continue
            wq = (1.0 + log10(tf)) * idf
            q_weights[t] = (wq, idf)
            q_norm_sq += wq * wq
        if q_norm_sq == 0.0:
            return []
        q_norm = math.sqrt(q_norm_sq)
        d_norms = self._doc_norms(index)

        dot = {}
        for t, (wq, idf) in q_weights.items():
            for item in index._postings.get(t, ()):
                docid, tf = item[0], item[1]
                wd = (1.0 + log10(tf)) * idf
                dot[docid] = dot.get(docid, 0.0) + wd * wq

        scored = []
        for docid, num in dot.items():
            dn = d_norms.get(docid, 0.0)
            if dn > 0.0:
                scored.append((docid, num / (dn * q_norm)))
        return sorted(scored, key=lambda x: -x[1])


class BM25(RankingModel):
    """Okapi BM25 from 2-Poisson probabilistic model (Robertson & Walker, 1994; Slide-07-01):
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
        k1, b, avgdl = self.k1, self.b, index.avgdl
        dlen = index._doc_len
        base_norm = k1 * (1.0 - b)
        len_coef = k1 * b / avgdl
        for t in query:
            plist = index._postings.get(t)
            if not plist:
                continue
            idf = self.idf(index, t)
            scale = idf * (k1 + 1.0)
            for item in plist:
                docid, tf = item[0], item[1]
                acc[docid] = acc.get(docid, 0.0) + scale * tf / (tf + base_norm + len_coef * dlen[docid])
        return sorted(acc.items(), key=lambda x: -x[1])


class BM25Positional(BM25):
    """BM25 + ordered phrase/proximity scoring using PositionalIndex.

    Phase 1: Term-at-a-time BM25 across all matching documents.
    Phase 2: For the top `rerank_k` candidates, extracts positions in a single pass per query term
             and applies two-pointer proximity scoring over consecutive query term pairs (q_i, q_{i+1}):
             ptf(q_i, q_{i+1}, d) = sum over 1 <= p2 - p1 <= window of 1 / (p2 - p1).
    """

    name = "bm25-pos"

    def __init__(self, k1=1.2, b=0.75, alpha=0.5, window=4, rerank_k=100):
        super().__init__(k1=k1, b=b)
        self.alpha = alpha
        self.window = window
        self.rerank_k = rerank_k

    @staticmethod
    def _pair_proximity_tf(pos_a: list[int], pos_b: list[int], window: int) -> float:
        """Two-pointer proximity frequency: sum of 1 / (p2 - p1) for closest ordered pairs within window."""
        ptf = 0.0
        i = j = 0
        na, nb = len(pos_a), len(pos_b)
        while i < na and j < nb:
            diff = pos_b[j] - pos_a[i]
            if diff < 1:
                j += 1
            elif diff > window:
                i += 1
            else:
                # Advance i if a closer p1 still precedes pos_b[j]
                while i + 1 < na and 1 <= pos_b[j] - pos_a[i + 1] < diff:
                    i += 1
                    diff = pos_b[j] - pos_a[i]
                ptf += 1.0 / diff
                i += 1
                j += 1
        return ptf

    def rank(self, index, query):
        if not hasattr(index, "doc_positions"):
            raise TypeError("BM25Positional requires a PositionalIndex")
        ranked = super().rank(index, query)
        if len(query) < 2 or not ranked:
            return ranked

        pairs = [(query[i], query[i + 1], 0.5 * (self.idf(index, query[i]) + self.idf(index, query[i + 1])))
                 for i in range(len(query) - 1) if query[i] != query[i + 1]]
        if not pairs:
            return ranked

        from index.index import _vbyte_decode_gaps
        head = ranked[:self.rerank_k]
        tail = ranked[self.rerank_k:]
        top_set = {d for d, _ in head}
        # Single scan per unique query term instead of binary-searching per candidate doc
        doc_pos = {}
        for t in {x for a, b, _ in pairs for x in (a, b)}:
            pos_by_doc = {}
            for docid, _, raw in index._postings.get(t, ()):
                if docid in top_set:
                    pos_by_doc[docid] = _vbyte_decode_gaps(raw)
            doc_pos[t] = pos_by_doc

        k1, b, avgdl = self.k1, self.b, index.avgdl
        dlen = index._doc_len
        boosted = []
        for docid, base_score in head:
            norm = k1 * (1.0 - b + b * dlen[docid] / avgdl)
            prox_bonus = 0.0
            for t1, t2, pair_idf in pairs:
                p1 = doc_pos[t1].get(docid)
                if not p1:
                    continue
                p2 = doc_pos[t2].get(docid)
                if not p2:
                    continue
                ptf = self._pair_proximity_tf(p1, p2, self.window)
                if ptf > 0.0:
                    prox_bonus += pair_idf * ptf * (k1 + 1.0) / (ptf + norm)
            boosted.append((docid, base_score + self.alpha * prox_bonus))
        boosted.sort(key=lambda x: -x[1])
        return boosted + tail
