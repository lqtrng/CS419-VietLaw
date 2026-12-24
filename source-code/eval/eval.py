# score a pipeline (bm25.py, dense.py or hybrid.py) against a dataset
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # source-code/, for the imports below
from bm25 import BM25Pipeline  # noqa: E402
from dense import DensePipeline  # noqa: E402
from hybrid import HybridPipeline  # noqa: E402
from index.index import InvertedIndex, PositionalIndex  # noqa: E402
from pipeline import Dataset  # noqa: E402
from query.query import BM25, BM25PRF, BM25Positional, LMDirichlet, TFIDF  # noqa: E402
from terms.terms import BestStratTerms, PorterTerms, SnowballTerms, ViSyllableTerms, ViWordTerms  # noqa: E402


class Report:
    """Per-query scores of one run; prints the means and writes the rows as a TSV."""

    COLUMNS = ("AP", "P", "R", "F1", "11pt", "retrieved", "relevant")

    def __init__(self, name, rows, n_queries, seconds):
        self.name, self.rows, self.n_queries, self.seconds = name, rows, n_queries, seconds

    def mean(self, column):
        i = self.COLUMNS.index(column) + 1
        return sum(r[i] for r in self.rows) / len(self.rows)

    def __str__(self):
        return (f"{self.name}: {self.n_queries} queries, {len(self.rows)} judged, {self.seconds:.1f}s\n"
                f"MAP {self.mean('AP'):.4f}  P {self.mean('P'):.4f}  R {self.mean('R'):.4f}  F1 {self.mean('F1'):.4f}"
                f"  (11pt MAP {self.mean('11pt'):.4f})\n"
                f"mean retrieved per query {self.mean('retrieved'):.0f}")

    def write(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("qid\t" + "\t".join(self.COLUMNS) + "\n")
            for r in self.rows:
                f.write("%s\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%d\t%d\n" % r)


class Evaluator:
    """Scores a Pipeline's results against the dataset's qrels.

    Metrics, averaged over judged queries (queries with at least one relevant document):
      MAP    AP = (1 / |relevant|) * sum of precision at the rank of each relevant document retrieved
      P, R   on the whole retrieved set (every document the model returns, no cut-off); F1 = 2PR / (P + R) per query
      11pt   11-point interpolated MAP on the top 1000, as Codabench scored it (for comparison only)
    """

    def __init__(self, qrels: dict, depth_11pt=1000):
        self.qrels, self.depth_11pt = qrels, depth_11pt

    def evaluate(self, pipeline) -> Report:
        t0 = time.time()
        results = pipeline.run()
        rows = []
        for q, ranking in results.items():
            rel = set(self.qrels.get(q, {}))
            if rel:
                rows.append((q, *self.score([d for d, _ in ranking], rel)))
        return Report(pipeline.name, rows, len(results), time.time() - t0)

    def score(self, ranked, rel):
        hit = len(rel.intersection(ranked))
        p = hit / len(ranked) if ranked else 0.0
        r = hit / len(rel)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return self.average_precision(ranked, rel), p, r, f1, self.eleven_point(ranked, rel), len(ranked), len(rel)

    @staticmethod
    def average_precision(ranked, rel):
        hits, total = 0, 0.0
        for k, d in enumerate(ranked, 1):
            if d in rel:
                hits += 1
                total += hits / k
        return total / len(rel)

    def eleven_point(self, ranked, rel):
        hits, pts = 0, []
        for k, d in enumerate(ranked[:self.depth_11pt], 1):
            if d in rel:
                hits += 1
                pts.append((hits / len(rel), hits / k))
        return sum(max((p for r, p in pts if r >= lvl / 10), default=0.0) for lvl in range(11)) / 11


def main():
    """Usage (from source-code/):
    python eval/eval.py DATASET [--collection NAME] [--pipeline bm25|dense|hybrid]
      bm25, hybrid:  [--terms porter|snowball|vi-syllable|vi-word|best-strat]
                     [--model tfidf|bm25|lm-dir|bm25-pos|bm25-prf]   (default: bm25; bm25-pos in hybrid)
                     [--index inv|pos]
        bm25-pos and bm25-prf need term positions. --index pos reads them from the positional index; --index inv
        turns it off and finds them by brute force, scanning each candidate document. Same ranking, slower.
      hybrid:        [--rrf-k 60] [--bm25-weight 0.5] [--rerank] [--rerank-k 50]
    dense and hybrid need the models: python download_models.py"""
    terms = {c.name: c for c in (PorterTerms, SnowballTerms, ViSyllableTerms, ViWordTerms, BestStratTerms)}
    models = {c.name: c for c in (TFIDF, BM25, LMDirichlet, BM25Positional, BM25PRF)}
    indexes = {c.name: c for c in (InvertedIndex, PositionalIndex)}
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--collection")
    ap.add_argument("--pipeline", default="bm25", choices=("bm25", "dense", "hybrid"))
    ap.add_argument("--terms", choices=terms)
    ap.add_argument("--model", choices=models)
    ap.add_argument("--index", choices=indexes)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--bm25-weight", type=float, default=0.5)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--rerank-k", type=int, default=50)
    a = ap.parse_args()
    if a.pipeline == "dense" and (a.terms or a.model or a.index):
        ap.error("--terms, --model and --index are for the bm25 and hybrid pipelines")
    if a.pipeline != "hybrid" and a.rerank:
        ap.error("--rerank needs --pipeline hybrid")

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    miscellaneous = os.path.join(repo, "miscellaneous")
    dataset = Dataset(os.path.join(repo, "datasets", a.dataset))
    if a.collection:
        dataset = dataset.subset(a.collection)

    if a.pipeline != "dense":
        model = models[a.model or ("bm25-pos" if a.pipeline == "hybrid" else "bm25")]()
        pipeline = BM25Pipeline(dataset, terms[a.terms or "porter"](), model, indexes[a.index] if a.index else None)
    if a.pipeline != "bm25":
        from terms.encoder import BGEM3Encoder
        dense = DensePipeline(dataset, BGEM3Encoder())
        if a.pipeline == "dense":
            pipeline = dense
        else:
            reranker = None
            if a.rerank:
                from query.reranker import CrossReranker
                reranker = CrossReranker()
            pipeline = HybridPipeline(pipeline, dense, reranker, a.rrf_k, a.rerank_k, a.bm25_weight)

    report = Evaluator(dataset.qrels()).evaluate(pipeline)
    print(report)
    out = os.path.join(miscellaneous, "runs", pipeline.name + ".tsv")
    report.write(out)
    print("per-query scores:", out)


if __name__ == "__main__":
    main()
