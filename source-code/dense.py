# dense pipeline: bge-m3 passages -> flat vector index -> cosine, best passage per document
from index.index import DenseIndex
from pipeline import Pipeline
from query.query import DenseCosine


class DensePipeline(Pipeline):
    def __init__(self, dataset, encoder, model=None):
        self.dataset, self.encoder, self.model = dataset, encoder, model or DenseCosine()
        self._index = self._texts = None
        self._qvecs = {}

    @property
    def name(self):
        return f"{self.dataset.name}-{self.encoder.name}-{self.model.name}"

    @property
    def index(self) -> DenseIndex:
        if self._index is None:
            self._index = DenseIndex.load_or_build(f"{self.dataset.name}-{self.encoder.name}",
                                                   self.dataset.docs, self.encoder)
        return self._index

    def prepare(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self._qvecs]
        if new:
            self._qvecs.update(zip(new, self.encoder.encode([self.encoder.normalize(t) for t in new])))

    def query_vector(self, text):
        self.prepare([text])
        return self._qvecs[text]

    def search(self, text):
        return self.model.rank(self.index, self.query_vector(text))

    def best_passage(self, docid, text) -> str:
        """Text of the document's passage closest to the query, as the encoder read it."""
        if self._texts is None:
            self._texts = dict(self.dataset.docs())
        doc = self.encoder.normalize(self._texts[docid])
        return self.encoder.passage(doc, *self.index.best_passage(docid, self.query_vector(text)))
