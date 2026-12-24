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

    def _apply_proximity(self, index, query, ranked):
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

    def rank(self, index, query):
        if not hasattr(index, "doc_positions"):
            raise TypeError("BM25Positional requires a PositionalIndex")
        return self._apply_proximity(index, query, super().rank(index, query))


class LMDirichlet(RankingModel):
    """Unigram Language Model with Dirichlet Prior Smoothing (Slide-08-01; Zhai & Lafferty, 2001):
        p(t | M_d) = (tf(t, d) + mu * p(t | D)) / (|d| + mu),   p(t | D) = F_t / sum_v F_v
        RSV(d, q)  = sum_{t in q & d} ln(1 + tf(t, d) / (mu * p(t | D))) + |q| * ln(mu / (|d| + mu))
    Term-at-a-time over matching documents; collection frequencies cached lazily once per index."""

    name = "lm-dir"

    def __init__(self, mu=2000.0):
        self.mu = float(mu)
        self._coll_cache = {}

    def _coll_probs(self, index) -> dict[str, float]:
        key = id(index)
        probs = self._coll_cache.get(key)
        if probs is not None:
            return probs
        total = max(index.total_tokens, 1)
        probs = {t: sum(item[1] for item in plist) / total
                 for t, plist in index._postings.items()}
        self._coll_cache[key] = probs
        return probs

    def rank(self, index, query) -> list[tuple[str, float]]:
        if not query:
            return []
        probs = self._coll_probs(index)
        dlen = index._doc_len
        mu = self.mu
        log = math.log
        acc = {}
        matched_q_len = 0
        for t in query:
            p_bg = probs.get(t, 0.0)
            if p_bg <= 0.0:
                continue
            matched_q_len += 1
            denom = mu * p_bg
            for item in index._postings.get(t, ()):
                docid, tf = item[0], item[1]
                acc[docid] = acc.get(docid, 0.0) + log(1.0 + tf / denom)
        if not acc:
            return []
        scored = [(d, s + matched_q_len * log(mu / (dlen[d] + mu))) for d, s in acc.items()]
        return sorted(scored, key=lambda x: -x[1])


class BM25PRF(BM25Positional):
    """Okapi BM25 + Pseudo-Relevance Feedback (Slide-07-01; Robertson Offer Weight expansion).

    Pass 1: Initial ranking using BM25Positional (if PositionalIndex) or BM25 (if InvertedIndex).
    Feedback: Extracts top `fb_terms` expansion terms from the top `fb_docs` pseudo-relevant documents
              using Robertson-Sparck Jones Offer Weight OW(t) = r_t * w_RSJ(t).
    Pass 2: Re-scores corpus with original query (weight 1.0) + expansion terms (weight `beta`),
            plus positional proximity bonus on original query pairs when given PositionalIndex.
    """

    name = "bm25-prf"

    def __init__(self, k1=1.2, b=0.75, alpha=0.5, window=4, rerank_k=100,
                 fb_docs=5, fb_terms=10, beta=0.25):
        super().__init__(k1=k1, b=b, alpha=alpha, window=window, rerank_k=rerank_k)
        self.fb_docs = fb_docs
        self.fb_terms = fb_terms
        self.beta = beta
        self._fwd_cache = {}

    def _doc_terms(self, index) -> dict[str, list[str]]:
        """Lazy in-memory forward map {docid: [discriminative terms]} built once per index."""
        key = id(index)
        fwd = self._fwd_cache.get(key)
        if fwd is not None:
            return fwd
        max_df = max(2, int(0.25 * index.N))
        fwd = {}
        for t, plist in index._postings.items():
            df = len(plist)
            if 2 <= df <= max_df:
                for item in plist:
                    fwd.setdefault(item[0], []).append(t)
        self._fwd_cache[key] = fwd
        return fwd

    def _expand_terms(self, index, query_set: set[str], top_docs: list[str]) -> list[tuple[str, float]]:
        M = len(top_docs)
        if M < 2:
            return []
        fwd = self._doc_terms(index)
        r_counts = Counter()
        for d in top_docs:
            for t in fwd.get(d, ()):
                if t not in query_set:
                    r_counts[t] += 1

        N = index.N
        scored = []
        min_r = 2 if M >= 3 else 1
        for t, r in r_counts.items():
            if r < min_r:
                continue
            df = index.df(t)
            num = (r + 0.5) * max(N - df - M + r + 0.5, 0.5)
            den = (M - r + 0.5) * max(df - r + 0.5, 0.5)
            rsj = math.log(num / den)
            if rsj > 0.0:
                scored.append((t, r * rsj))
        if not scored:
            return []
        scored.sort(key=lambda x: -x[1])
        top_exp = scored[:self.fb_terms]
        max_ow = top_exp[0][1]
        return [(t, self.beta * ow / max_ow) for t, ow in top_exp]

    def rank(self, index, query) -> list[tuple[str, float]]:
        if not query:
            return []
        use_pos = hasattr(index, "doc_positions")
        pass1 = super().rank(index, query) if use_pos else BM25.rank(self, index, query)
        if not pass1:
            return []
        top_docs = [d for d, _ in pass1[:self.fb_docs]]
        exp_terms = self._expand_terms(index, set(query), top_docs)
        if not exp_terms:
            return pass1

        # Weighted BM25 over original query (weight 1.0) + feedback expansion terms (weight <= beta)
        weighted_q = [(t, 1.0) for t in query] + exp_terms
        acc = {}
        k1, b, avgdl = self.k1, self.b, index.avgdl
        dlen = index._doc_len
        base_norm = k1 * (1.0 - b)
        len_coef = k1 * b / avgdl
        for t, q_w in weighted_q:
            plist = index._postings.get(t)
            if not plist:
                continue
            scale = q_w * self.idf(index, t) * (k1 + 1.0)
            for item in plist:
                docid, tf = item[0], item[1]
                acc[docid] = acc.get(docid, 0.0) + scale * tf / (tf + base_norm + len_coef * dlen[docid])
        ranked = sorted(acc.items(), key=lambda x: -x[1])
        return self._apply_proximity(index, query, ranked) if use_pos else ranked


class DenseCosine(RankingModel):
    """Exact dense retrieval on a DenseIndex: score(d, q) = max over the passages p of d of cos(p, q).
    The query is an L2-normalized vector. Every document gets a score, so the whole collection is returned."""

    name = "dense"

    def rank(self, index, query):
        scores = index.doc_scores(query)
        return [(index.docids[i], float(scores[i])) for i in (-scores).argsort(kind="stable")]


def rrf(rankings, k=60, weights=None) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): score(d) = sum over the rankings i of w_i / (k + rank of d in i).
    Equal weights (w_i = 1) by default. A document missing from a ranking gets nothing from it."""
    acc = {}
    for ranking, w in zip(rankings, weights or [1.0] * len(rankings)):
        for r, (docid, _) in enumerate(ranking, 1):
            acc[docid] = acc.get(docid, 0.0) + w / (k + r)
    return sorted(acc.items(), key=lambda x: -x[1])
