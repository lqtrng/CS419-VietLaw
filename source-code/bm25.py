# keyword pipeline: terms -> inverted / positional index -> TF-IDF, BM25, LM, BM25 + proximity, BM25 + PRF
from index.index import DocTerms, InvertedIndex, PositionalIndex
from pipeline import Pipeline
from query.query import BM25Positional


class BM25Pipeline(Pipeline):
    """Wires a TermStrategy, an Index class (InvertedIndex or PositionalIndex), and a RankingModel
    over a Dataset; the index class stores its built file in index/storage/.
    The default model is BM25 + proximity on a PositionalIndex, the best keyword run on VBPL."""

    def __init__(self, dataset, terms, model=None, index_cls=None):
        self.dataset, self.terms = dataset, terms
        self.model = model or BM25Positional()
        self.index_cls = index_cls or (PositionalIndex if type(self.model) is BM25Positional else InvertedIndex)
        self._index = self._doc_terms = None

    @property
    def _index_name(self):
        suffix = "" if self.index_cls is InvertedIndex else f"-{self.index_cls.name}"
        return f"{self.dataset.name}-{self.terms.name}{suffix}"

    @property
    def name(self):
        return f"{self._index_name}-{self.model.name}"

    @property
    def index(self) -> InvertedIndex:
        if self._index is None:
            self._index = self.index_cls.load_or_build(self._index_name, self.doc_terms, lambda terms: terms)
            self._index.doc_terms = self.doc_terms
        return self._index

    def doc_terms(self) -> DocTerms:
        """The terms of every document, extracted once: both kinds of index are built from them."""
        if self._doc_terms is None:
            self._doc_terms = DocTerms.load_or_build(f"{self.dataset.name}-{self.terms.name}",
                                                     self.dataset.docs, self.terms)
        return self._doc_terms

    def search(self, text):
        return self.model.rank(self.index, self.terms(text))
