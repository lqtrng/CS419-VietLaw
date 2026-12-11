# Lirary for indexing strategy
# Store indexing result somewhere
import os
import pickle


class InvertedIndex:
    """Inverted index built by hand: term -> postings list of (docid, tf), plus document lengths.

    It stores raw counts only (no model weights), so any ranking model in query/ can read it.
    Built indexes are stored in index/storage/ as <name>.pkl.
    """

    STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage")

    def __init__(self, postings: dict, doc_len: dict):
        self._postings = postings            # {term: [(docid, tf), ...]}, docids in corpus order
        self._doc_len = doc_len              # {docid: number of terms}
        self.N = len(doc_len)
        self.avgdl = sum(doc_len.values()) / max(self.N, 1)

    @classmethod
    def build(cls, docs, terms):
        """docs: iterable of (docid, text); terms: a TermStrategy."""
        postings, doc_len = {}, {}
        for docid, text in docs:
            tf = {}
            for t in terms(text):
                tf[t] = tf.get(t, 0) + 1
            doc_len[docid] = sum(tf.values())
            for t, c in tf.items():
                postings.setdefault(t, []).append((docid, c))
        return cls(postings, doc_len)

    def postings(self, term) -> list:
        return self._postings.get(term, [])

    def df(self, term) -> int:
        return len(self._postings.get(term, ()))

    def doc_len(self, docid) -> int:
        return self._doc_len[docid]

    @classmethod
    def path(cls, name):
        return os.path.join(cls.STORE, f"{name}.pkl")

    def save(self, name):
        with open(self.path(name), "wb") as f:
            pickle.dump((self._postings, self._doc_len), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, name):
        with open(cls.path(name), "rb") as f:
            return cls(*pickle.load(f))

    @classmethod
    def load_or_build(cls, name, docs, terms):
        """The stored index <name>, or build it from docs() (a callable, only called when needed) and store it."""
        if os.path.exists(cls.path(name)):
            return cls.load(name)
        index = cls.build(docs(), terms)
        index.save(name)
        return index
