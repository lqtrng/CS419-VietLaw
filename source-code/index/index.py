# Library for indexing strategies
# Built indexes are stored in index/storage/ as <name>.pkl.
import os
import pickle
from array import array

import numpy as np


def _vbyte_encode_gaps(positions: list[int]) -> bytes:
    """Variable-Byte encode sorted non-negative positions as delta gaps."""
    out = bytearray()
    prev = 0
    for p in positions:
        gap = p - prev
        prev = p
        while gap >= 0x80:
            out.append(gap & 0x7F)
            gap >>= 7
        out.append(gap | 0x80)
    return bytes(out)


def _vbyte_decode_gaps(data: bytes) -> list[int]:
    """Decode Variable-Byte gap-encoded bytes back to sorted positions."""
    out = []
    prev = val = shift = 0
    for b in data:
        if b & 0x80:
            prev += val | ((b & 0x7F) << shift)
            out.append(prev)
            val = shift = 0
        else:
            val |= b << shift
            shift += 7
    return out


class DocTerms:
    """The documents after term extraction: docid -> its terms in order. Not an index: finding a term means scanning.

    Every index of a dataset and term strategy is built from this one file, so they always hold the same terms.
    Without a positional index, it is also what the brute-force search for positions scans.
    Stored in index/storage/ as <name>-docs.pkl, each term as its number in the vocabulary."""

    def __init__(self, vocab: list, rows: dict):
        self._vocab, self._rows = vocab, rows       # rows: {docid: array of term numbers}
        self._id = {t: i for i, t in enumerate(vocab)}

    @classmethod
    def build(cls, docs):
        """docs: iterable of (docid, list of terms)."""
        ids, rows = {}, {}
        for docid, terms in docs:
            rows[docid] = array("I", [ids.setdefault(t, len(ids)) for t in terms])
        return cls(list(ids), rows)

    def __iter__(self):
        for docid, row in self._rows.items():
            yield docid, [self._vocab[i] for i in row]

    def scan(self, docid, terms) -> dict[str, list[int]]:
        """Brute force: read the whole document once and note where each of the terms occurs."""
        found = {self._id[t]: [] for t in terms if t in self._id}
        for pos, i in enumerate(self._rows[docid]):
            if i in found:
                found[i].append(pos)
        return {self._vocab[i]: positions for i, positions in found.items()}

    @staticmethod
    def path(name):
        return os.path.join(InvertedIndex.STORE, f"{name}-docs.pkl")

    def save(self, name):
        os.makedirs(InvertedIndex.STORE, exist_ok=True)
        with open(self.path(name), "wb") as f:
            pickle.dump((self._vocab, self._rows), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_or_build(cls, name, docs, terms):
        """The stored file, or extract the terms of docs() (a callable) and store them."""
        if os.path.exists(cls.path(name)):
            with open(cls.path(name), "rb") as f:
                return cls(*pickle.load(f))
        doc_terms = cls.build((docid, terms(text)) for docid, text in docs())
        doc_terms.save(name)
        return doc_terms


class InvertedIndex:
    """Inverted index built by hand: term -> postings list of (docid, tf), plus document lengths.

    It stores raw counts only (no model weights), so any ranking model in query/ can read it.
    Built indexes are stored in index/storage/ as <name>.pkl.
    """

    name = "inv"
    STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage")

    def __init__(self, postings: dict, doc_len: dict):
        self._postings = postings            # {term: [(docid, tf), ...]}, docids in corpus order
        self._doc_len = doc_len              # {docid: number of terms}
        self.N = len(doc_len)
        self.avgdl = sum(doc_len.values()) / max(self.N, 1)
        self.doc_terms = None                # callable giving the DocTerms, needed only by positions_in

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

    def positions_in(self, terms, docids) -> dict[str, dict[str, list[int]]]:
        """{term: {docid: positions}} for the given documents. This index has no positions: brute force."""
        if self.doc_terms is None:
            raise ValueError("an index without positions needs doc_terms to look for them")
        out, doc_terms = {t: {} for t in terms}, self.doc_terms()
        for docid in docids:
            for t, positions in doc_terms.scan(docid, terms).items():
                if positions:
                    out[t][docid] = positions
        return out

    def doc_len(self, docid) -> int:
        return self._doc_len[docid]

    @property
    def vocab_size(self) -> int:
        return len(self._postings)

    @property
    def total_tokens(self) -> int:
        return sum(self._doc_len.values())

    @classmethod
    def path(cls, name):
        return os.path.join(cls.STORE, f"{name}.pkl")

    def save(self, name):
        os.makedirs(self.STORE, exist_ok=True)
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


class PositionalIndex(InvertedIndex):
    """Positional inverted index built by hand: term -> [(docid, tf, vbyte_gap_positions), ...].

    Positions are gap-encoded with Variable-Byte compression to stay compact on long legal corpora.
    Exposes the same (docid, tf) postings interface as InvertedIndex, plus O(log df) binary-search
    position lookup and exact/proximity phrase intersection.
    """

    name = "pos"

    def __init__(self, postings: dict, doc_len: dict):
        super().__init__(postings, doc_len)
        self._doc_order = {docid: i for i, docid in enumerate(doc_len)}

    @classmethod
    def build(cls, docs, terms):
        postings, doc_len = {}, {}
        for docid, text in docs:
            tokens = terms(text)
            pos_map = {}
            for pos, t in enumerate(tokens):
                pos_map.setdefault(t, []).append(pos)
            doc_len[docid] = len(tokens)
            for t, positions in pos_map.items():
                postings.setdefault(t, []).append((docid, len(positions), _vbyte_encode_gaps(positions)))
        return cls(postings, doc_len)

    def postings(self, term) -> list[tuple[str, int]]:
        return [(d, tf) for d, tf, _ in self._postings.get(term, ())]

    def positions(self, term) -> list[tuple[str, list[int]]]:
        return [(d, _vbyte_decode_gaps(raw)) for d, _, raw in self._postings.get(term, ())]

    def positions_in(self, terms, docids) -> dict[str, dict[str, list[int]]]:
        """Same result as InvertedIndex.positions_in, read from the postings: one pass per term, no document is read."""
        docids = set(docids)
        return {t: {d: _vbyte_decode_gaps(raw) for d, _, raw in self._postings.get(t, ()) if d in docids}
                for t in terms}

    def doc_positions(self, term: str, docid: str) -> list[int]:
        """Binary search corpus-ordered postings for docid and VByte-decode its position list."""
        plist = self._postings.get(term)
        target = self._doc_order.get(docid)
        if not plist or target is None:
            return []
        lo, hi = 0, len(plist) - 1
        order = self._doc_order
        while lo <= hi:
            mid = (lo + hi) >> 1
            m_ord = order[plist[mid][0]]
            if m_ord == target:
                return _vbyte_decode_gaps(plist[mid][2])
            if m_ord < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return []

    def phrase_search(self, query_terms: list[str], max_gap: int = 1) -> list[tuple[str, int]]:
        """Two-pointer positional intersection for ordered phrase / proximity queries.
        Returns [(docid, occurrence_count)] sorted by descending match count.
        max_gap=1 matches exact consecutive phrases; max_gap=k allows up to k-1 intervening terms."""
        if not query_terms:
            return []
        first = self._postings.get(query_terms[0])
        if not first:
            return []
        # Current matches: list of (doc_order, docid, ending_positions)
        order = self._doc_order
        matches = [(order[d], d, _vbyte_decode_gaps(raw)) for d, _, raw in first]
        for term in query_terms[1:]:
            plist = self._postings.get(term)
            if not plist or not matches:
                return []
            nxt = []
            i = j = 0
            n_m, n_p = len(matches), len(plist)
            while i < n_m and j < n_p:
                ord_m, docid, pos_a = matches[i]
                ord_p = order[plist[j][0]]
                if ord_m == ord_p:
                    pos_b = _vbyte_decode_gaps(plist[j][2])
                    end_pos = _intersect_positions(pos_a, pos_b, max_gap)
                    if end_pos:
                        nxt.append((ord_m, docid, end_pos))
                    i += 1
                    j += 1
                elif ord_m < ord_p:
                    i += 1
                else:
                    j += 1
            matches = nxt
        return sorted(((d, len(pos)) for _, d, pos in matches), key=lambda x: -x[1])


def _intersect_positions(pos_a: list[int], pos_b: list[int], max_gap: int) -> list[int]:
    """Two-pointer merge finding all p2 in pos_b with 1 <= p2 - p1 <= max_gap for some p1 in pos_a."""
    out = []
    i = j = 0
    na, nb = len(pos_a), len(pos_b)
    while i < na and j < nb:
        diff = pos_b[j] - pos_a[i]
        if 1 <= diff <= max_gap:
            out.append(pos_b[j])
            j += 1
        elif diff < 1:
            j += 1
        else:
            i += 1
    return out


class DenseIndex:
    """Flat (exact) vector index built by hand: one vector per passage; a document's score is that of its best passage.

    spans[i] = (docid, start, end) says which part of the document vector i stands for; the passages of one
    document are adjacent. Vectors are stored as float16 in shards <name>-00.pkl, <name>-01.pkl, ...
    that stay under the 99 MiB file limit of RULES.md."""

    name = "dense"
    STORE = InvertedIndex.STORE
    SHARD_BYTES = 80 * 2**20

    def __init__(self, spans: list, vectors: np.ndarray):
        self.spans = spans
        self.vectors = vectors.astype(np.float16).astype(np.float32)  # same rounding as a stored index
        self.docids, starts = [], []
        for i, (docid, _, _) in enumerate(spans):
            if not self.docids or docid != self.docids[-1]:
                self.docids.append(docid)
                starts.append(i)
        self._starts = np.array(starts)
        self._row = {d: k for k, d in enumerate(self.docids)}
        self.N = len(self.docids)

    @classmethod
    def build(cls, docs, encoder):
        """docs: iterable of (docid, text); encoder: gives split(), passage() and encode() (terms/encoder.py)."""
        spans, passages = [], []
        for docid, text in docs:
            text = encoder.normalize(text)
            for a, b in encoder.split(text):
                spans.append((docid, a, b))
                passages.append(encoder.passage(text, a, b))
        return cls(spans, encoder.encode(passages, log=True))

    def doc_scores(self, qvec) -> np.ndarray:
        """Best passage score of every document, in the order of self.docids."""
        return np.maximum.reduceat(self.vectors @ qvec, self._starts)

    def best_passage(self, docid, qvec) -> tuple[int, int]:
        """(start, end) of the document's passage closest to the query."""
        k = self._row[docid]
        a = self._starts[k]
        b = self._starts[k + 1] if k + 1 < self.N else len(self.spans)
        return self.spans[a + int(np.argmax(self.vectors[a:b] @ qvec))][1:]

    @classmethod
    def path(cls, name, shard=0):
        return os.path.join(cls.STORE, f"{name}-{shard:02d}.pkl")

    def save(self, name):
        os.makedirs(self.STORE, exist_ok=True)
        half = self.vectors.astype(np.float16)
        step = max(1, self.SHARD_BYTES // (2 * half.shape[1]))
        cuts = range(0, len(half), step)
        for k, a in enumerate(cuts):
            with open(self.path(name, k), "wb") as f:
                pickle.dump((len(cuts), self.spans[a:a + step], half[a:a + step]), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, name):
        spans, parts, k, n = [], [], 0, 1
        while k < n:
            with open(cls.path(name, k), "rb") as f:
                n, s, v = pickle.load(f)
            spans.extend(s)
            parts.append(v)
            k += 1
        return cls(spans, np.concatenate(parts))

    @classmethod
    def load_or_build(cls, name, docs, encoder):
        if os.path.exists(cls.path(name)):
            return cls.load(name)
        index = cls.build(docs(), encoder)
        index.save(name)
        return index
