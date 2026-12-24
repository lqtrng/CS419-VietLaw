# hybrid pipeline: bm25.py + dense.py -> Reciprocal Rank Fusion -> optional cross-encoder on the top documents
import time

from pipeline import Pipeline
from query.query import rrf


class HybridPipeline(Pipeline):
    """1. Rank the collection with the keyword pipeline and with the dense pipeline.
    2. Fuse the two rankings by rank (RRF), since BM25 and cosine scores are on different scales;
       the keyword ranking weighs sparse_weight, the dense ranking 1 - sparse_weight.
    3. With a reranker, rescore the top rerank_k documents, each read through its passage closest to the query.
       They stay above the rest (score 1 + relevance); the documents below keep their RRF order."""

    def __init__(self, sparse, dense, reranker=None, rrf_k=60, rerank_k=50, sparse_weight=0.25):
        if sparse.dataset is not dense.dataset:
            raise ValueError("both pipelines must search the same dataset")
        self.dataset, self.sparse, self.dense = sparse.dataset, sparse, dense
        self.reranker, self.rrf_k, self.rerank_k = reranker, rrf_k, rerank_k
        self.sparse_weight = sparse_weight

    @property
    def name(self):
        rerank = f"-rerank{self.rerank_k}" if self.reranker else ""
        return f"{self.sparse.name}+{self.dense.encoder.name}-rrf-w{self.sparse_weight:g}{rerank}"

    def prepare(self, texts):
        self.sparse.prepare(texts)
        self.dense.prepare(texts)

    def search(self, text):
        fused = rrf([self.sparse.search(text), self.dense.search(text)], self.rrf_k,
                    [self.sparse_weight, 1.0 - self.sparse_weight])
        if self.reranker is None:
            return fused
        head = [d for d, _ in fused[:self.rerank_k]]
        scores = self.reranker.score(text, [self.dense.best_passage(d, text) for d in head])
        return sorted(((d, 1.0 + s) for d, s in zip(head, scores)), key=lambda x: -x[1]) + fused[self.rerank_k:]

    def run(self):
        if self.reranker is None:
            return super().run()
        queries, out, t0 = self.dataset.queries(), {}, time.time()  # the slow case: show progress
        self.prepare([t for _, t in queries])
        for i, (q, t) in enumerate(queries, 1):
            out[q] = self.search(t)
            if i % 50 == 0:
                print(f"  reranked {i}/{len(queries)} queries, {time.time() - t0:.0f}s", flush=True)
        return out
