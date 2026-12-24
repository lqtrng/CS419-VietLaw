# wiring the pipeline to be scored by eval.py
import glob
import json
import os

from index.index import DocTerms, InvertedIndex


class Dataset:
    """One folder of datasets/ (format in RULES.md).
    docs*.txt and queries.txt hold "<id>\\t<text>" lines; qrels.json {qid: {docid: 1}}; qsrc.json {qid: source}.
    docs-00.txt, docs-01.txt, ... are read in name order as one corpus."""

    def __init__(self, path, collection=None):
        self.path = os.path.abspath(path)
        self.collection = collection
        self.name = os.path.basename(self.path) + (f"-{collection}" if collection else "")
        self._docs = self._queries = None

    def subset(self, collection):
        """The same dataset restricted to one source collection of qsrc.json. Its documents are taken to share
        the id prefix (id // 100000) of that collection's query ids, as in datasets/cranfield."""
        return Dataset(self.path, collection)

    def docs(self) -> list[tuple[str, str]]:
        if self._docs is None:
            docs = []
            for p in sorted(glob.glob(os.path.join(self.path, "docs*.txt"))):
                docs.extend(self._read_tsv(p))
            if self.collection:
                prefixes = {int(q) // 100000 for q in self._collection_qids()}
                docs = [(d, t) for d, t in docs if int(d) // 100000 in prefixes]
            self._docs = docs
        return self._docs

    def queries(self) -> list[tuple[str, str]]:
        if self._queries is None:
            qs = self._read_tsv(os.path.join(self.path, "queries.txt"))
            if self.collection:
                keep = self._collection_qids()
                qs = [(q, t) for q, t in qs if q in keep]
            self._queries = qs
        return self._queries

    def qrels(self) -> dict:
        return self._read_json("qrels.json")

    def _collection_qids(self):
        return {q for q, s in self._read_json("qsrc.json").items() if s == self.collection}

    def _read_json(self, name):
        with open(os.path.join(self.path, name), encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _read_tsv(path):
        """[(id, text)], whitespace runs collapsed as in new-codabench's reader."""
        out = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                a, _, b = line.rstrip("\r\n").partition("\t")
                if a.strip():
                    out.append((a.strip(), " ".join(b.split())))
        return out


class Pipeline:
    """Wires a TermStrategy, an Index class (InvertedIndex or PositionalIndex), and a RankingModel
    over a Dataset; the index class stores its built file in index/storage/.
    encode_query turns a query text into the form the model reads; by default the TermStrategy's terms."""

    def __init__(self, dataset, terms, model, encode_query=None, index_cls=InvertedIndex):
        self.dataset, self.terms, self.model = dataset, terms, model
        self.encode_query = encode_query or terms
        self.index_cls = index_cls
        self._index = self._doc_terms = None

    @property
    def _index_suffix(self):
        return "" if self.index_cls is InvertedIndex else f"-{self.index_cls.name}"

    @property
    def name(self):
        return f"{self.dataset.name}-{self.terms.name}{self._index_suffix}-{self.model.name}"

    @property
    def index(self) -> InvertedIndex:
        if self._index is None:
            self._index = self.index_cls.load_or_build(
                f"{self.dataset.name}-{self.terms.name}{self._index_suffix}",
                self.doc_terms, lambda terms: terms)
            self._index.doc_terms = self.doc_terms
        return self._index

    def doc_terms(self) -> DocTerms:
        """The terms of every document, extracted once: both kinds of index are built from them."""
        if self._doc_terms is None:
            self._doc_terms = DocTerms.load_or_build(f"{self.dataset.name}-{self.terms.name}",
                                                     self.dataset.docs, self.terms)
        return self._doc_terms

    def search(self, text) -> list[tuple[str, float]]:
        return self.model.rank(self.index, self.encode_query(text))

    def run(self) -> dict:
        """{qid: [(docid, score), ...] best first} for every query of the dataset."""
        return {q: self.search(t) for q, t in self.dataset.queries()}
