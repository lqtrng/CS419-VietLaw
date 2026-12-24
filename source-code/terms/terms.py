# Library for term strategies
import os
import re
import unicodedata
from abc import ABC, abstractmethod

from terms.vi_stopwords import VI_ABBREV, VI_STOPWORDS


# Matches Vietnamese legal document codes such as 100/2019/nđ-cp, 01/2009/tt-bnn
_LEGAL_CODE = r"\d+/\d{4}/[^\W\d_][^\W_]*(?:-[^\W_]+)*"
# Wider, case-sensitive form (needs capitals): 804-QĐ/ĐĐ, 15/NĐ-CP, 01/2009/TTLT-BTC-BNN
_LEGAL_CODE_UPPER = (r"\b\d+[A-Za-zĐđ]{0,2}(?:[/-]\d{4})?(?:[/-][A-ZĐƯÔÂĂÊƠ]{2}[\w&]*)"
                     r"(?:[/-][A-ZĐƯÔÂĂÊƠ][\w&]*)*")


class TermStrategy(ABC):
    """Base class. A term strategy is a way to extract a list of 'terms' from a text."""

    name = "base"

    @abstractmethod
    def __call__(self, text: str) -> list[str]:
        ...


class PorterTerms(TermStrategy):
    """Ported from new-codabench (archive/model_lexical_0321.py, `words`): lowercase, ASCII words [a-z0-9]+,
    English stopwords removed, 1-letter words and pure numbers dropped, Porter stemming.
    English only: letters with diacritics are not matched, so it is unsuitable for Vietnamese."""

    name = "porter"
    _STOP = frozenset("""a about above after again against all am an and any are as at be because been before being below
    between both but by can cannot could did do does doing down during each few for from further had has have having he her
    here hers herself him himself his how i if in into is it its itself me more most my myself no nor not of off on once only
    or other ought our ours ourselves out over own same she should so some such than that the their theirs them themselves
    then there these they this those through to too under until up very was we were what when where which while who whom why
    with would you your yours yourself yourselves also may will shall must might us""".split())
    _TOKEN = re.compile(r"[a-z0-9]+")

    def __init__(self):
        from nltk.stem import PorterStemmer
        self._stemmer = PorterStemmer()
        self._cache = {}

    def _stem(self, word):
        s = self._cache.get(word)
        if s is None:
            s = self._cache[word] = self._stemmer.stem(word)
        return s

    def __call__(self, text):
        return [self._stem(w) for w in self._TOKEN.findall(text.lower())
                if w not in self._STOP and len(w) > 1 and not w.isdigit()]


class SnowballTerms(TermStrategy):
    """English Snowball (Porter2) stemmer (Slide-02-01) with hyphenated scientific compound support:
    extracts hyphenated compounds (e.g. 'high-speed', 'boundary-layer') alongside their stemmed
    parts, removes English stopwords, 1-letter tokens, and pure numbers."""

    name = "snowball"
    _STOP = PorterTerms._STOP
    _TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

    def __init__(self):
        from nltk.stem.snowball import SnowballStemmer
        self._stemmer = SnowballStemmer("english")
        self._cache = {}

    def _stem(self, word):
        s = self._cache.get(word)
        if s is None:
            s = self._cache[word] = self._stemmer.stem(word)
        return s

    def __call__(self, text: str) -> list[str]:
        out = []
        for tok in self._TOKEN.findall(text.lower()):
            if "-" in tok:
                parts = [self._stem(p) for p in tok.split("-")
                         if p not in self._STOP and len(p) > 1 and not p.isdigit()]
                if len(parts) >= 2:
                    out.append("-".join(parts))
                out.extend(parts)
            elif tok not in self._STOP and len(tok) > 1 and not tok.isdigit():
                out.append(self._stem(tok))
        return out


class ViSyllableTerms(TermStrategy):
    """Vietnamese syllable-level terms: Unicode NFC normalization, lowercase, preserves Vietnamese
    diacritics and legal document codes (e.g. 100/2019/nđ-cp), removes punctuation, single-char
    tokens, pure numbers, and Vietnamese stopwords."""

    name = "vi-syllable"
    _TOKEN = re.compile(rf"{_LEGAL_CODE}|[^\W_]+")

    def __call__(self, text: str) -> list[str]:
        norm = unicodedata.normalize("NFC", text).lower()
        return [w for w in self._TOKEN.findall(norm)
                if w not in VI_STOPWORDS and len(w) > 1 and not w.isdigit()]


class ViWordTerms(TermStrategy):
    """Vietnamese word-segmented terms using CRF word segmentation (pyvi ViTokenizer):
    Unicode NFC normalization, preserves legal document codes, expands universal Vietnamese legal
    abbreviations (VI_ABBREV), joins multi-syllable compound words with '_' (e.g. 'tài_sản',
    'pháp_luật', 'nhà_thầu'), removes stopwords and noise."""

    name = "vi-word"
    _CODE_UPPER = re.compile(_LEGAL_CODE_UPPER)
    _CODE = re.compile(_LEGAL_CODE, re.IGNORECASE)
    _ABBREV = re.compile(
        r"(?<![^\W_])(" + "|".join(sorted(VI_ABBREV, key=len, reverse=True)) + r")(?![^\W_])",
        re.IGNORECASE,
    )
    _TOKEN = re.compile(r"[^\W_]+(?:_[^\W_]+)*")

    def __init__(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pyvi import ViTokenizer
        self._tokenize = ViTokenizer.tokenize

    def __call__(self, text: str) -> list[str]:
        norm = unicodedata.normalize("NFC", text)
        codes = {}
        def _mask(m):
            key = f"lcode{len(codes)}x"
            codes[key] = m.group(0).lower()
            return f" {key} "
        masked = self._CODE.sub(_mask, self._CODE_UPPER.sub(_mask, norm))
        expanded = self._ABBREV.sub(lambda m: VI_ABBREV[m.group(1).lower()], masked)
        segmented = self._tokenize(expanded).lower()
        out = []
        for w in self._TOKEN.findall(segmented):
            w = codes.get(w, w)
            if w not in VI_STOPWORDS and len(w) > 1 and not w.isdigit():
                out.append(w)
        return out


class LegalTerms(TermStrategy):
    """Terms of Vietnamese legal texts (datasets/vbpl). Each step keeps what the steps before it have found:
      1. clean       drop the national title, the motto and ruled lines
      2. numbers     each document number (01/2009/TT-BNN, 804-QĐ/ĐĐ) becomes one term and is taken out, which cuts
                     the text into segments
      3. VnCoreNLP   NER, which includes word segmentation, on each segment: each named entity becomes one term
      4. dictionary  among the other words, a run of whole words that forms a legal term of terms/documents.parquet
                     (longest first) becomes one term; each word left is a term
    Terms are lowercase, NFC, with one tone-mark style (hòa -> hoà); syllables are joined by "_", punctuation is dropped.

    Needs Java 1.8+, `pip install py_vncorenlp pyarrow` and the VnCoreNLP model (about 130 MB) in $VNCORENLP_DIR,
    by default ~/.cache/vncorenlp. To get it, from inside that (empty) folder:
      python -c "import os, py_vncorenlp; py_vncorenlp.download_model(os.getcwd())"
    """

    name = "legal"
    DICTIONARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documents.parquet")
    MODEL_DIR = os.path.abspath(os.path.expanduser(os.environ.get("VNCORENLP_DIR", "~/.cache/vncorenlp")))

    # Without the motto next to it, the national title is dropped only in capitals: otherwise it is part of a sentence.
    _JUNK = re.compile(r"(?i:(?:cộng\s+h(?:òa|oà)\s+xã\s+hội\s+chủ\s+nghĩa\s+việt\s+nam\W*)?"
                       r"độc\s+lập\W{1,5}tự\s+do\W{1,5}hạnh\s+phúc)"
                       r"|CỘNG\s+H(?:ÒA|OÀ)\s+XÃ\s+HỘI\s+CHỦ\s+NGHĨA\s+VIỆT\s+NAM"
                       r"|[_\-–—]{3,}")
    _SYLLABLE = re.compile(r"\w+|[^\w\s]")      # a syllable or a punctuation mark
    # Number, optional year, then groups of letters: 01/2009/TT-BNN, 804-QĐ/ĐĐ, 45/2019/QH14, 04A-HBQP. Not dates.
    _NUMBER = re.compile(r"\b\d+[A-Za-zĐđ]{0,2}(?:[/-]\d{4})?(?:[/-][A-ZĐƯÔÂĂÊƠ]{2}[\w&]*)"
                         r"(?:[/-][A-ZĐƯÔÂĂÊƠ][\w&]*)*")
    # VnCoreNLP becomes very slow on long inputs: cut into pieces of at most ~4000 characters, after . or ; if possible.
    _PIECE = re.compile(r".{1,4000}[.;](?=\s|$)|.{1,4000}(?=\s|$)|.{1,4000}", re.S)
    _TONE = {"òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ", "òe": "oè", "óe": "oé", "ỏe": "oẻ",
             "õe": "oẽ", "ọe": "oẹ", "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ"}
    _TONE_RE = re.compile("|".join(_TONE))

    def __init__(self):
        self._model = None                      # loaded on first use: about 10 s
        self._dictionary = self._load_dictionary()
        self._longest = {}                      # {first syllable: length of the longest legal term it starts}
        for t in self._dictionary:
            self._longest[t[0]] = max(len(t), self._longest.get(t[0], 0))

    def __call__(self, text):
        text, terms, done = self.clean(text), [], 0
        for m in self._NUMBER.finditer(text):
            terms += self._segment_terms(text[done:m.start()])
            terms.append(self._normalize(m.group()))
            done = m.end()
        return terms + self._segment_terms(text[done:])

    def _segment_terms(self, text) -> list[str]:
        """Steps 3 and 4 on a segment without document numbers."""
        terms, words = [], []                   # words: the current run of words between two named entities
        for syllables, is_entity in self.annotate(text):
            if is_entity:
                terms += self.join_legal_terms(words) + [self._join(syllables)]
                words = []
            else:
                words.append(syllables)
        return [t for t in terms + self.join_legal_terms(words) if t]

    # Parts of a legal document with no value for retrieval (Nghị định 34/2016/NĐ-CP: opening, content, closing).
    # Opening, only before "Chương I" / "Điều 1": issuing agency, place and date, legal bases ("Căn cứ ...;",
    # "Theo/Xét đề nghị ...;"). Number and title are kept. Closing: signature block and recipients ("Nơi nhận:").
    _U = "".join(c for c in map(chr, range(0x41, 0x1EFA)) if c.isalpha() and c.isupper())
    _L = "".join(c for c in map(chr, range(0x41, 0x1EFA)) if c.isalpha() and c.islower())
    _OPENING_END = re.compile(r"Chương\s+(?:[IVXLC]+|\d+)\b|Điều\s+1\s*[.:]")
    _AGENCY = re.compile(rf"(?<=\.\s)(?:[{_U}&\-]+,?\s+){{1,15}}?(?:[_\-–—]{{3,}}\s*)?(?=CỘNG\s+H(?:ÒA|OÀ)\s+XÃ\s+HỘI|Số\s*:)"
                         rf"|(?<=[_\-–—]{{3}})\s*(?:[{_U}&\-]+,?\s+){{1,10}}?(?=Căn\s+cứ)")
    _PLACE_DATE = re.compile(rf"(?<!\S)(?:(?:TP|Tp)\.\s*)?(?:[{_U}][^\s,\d]*\s+){{0,4}}[{_U}][^\s,\d]*\s*,\s*"
                             r"[Nn]gày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}")
    _BASES = re.compile(r"(?:Căn\s+cứ|(?:Theo|Xét)\s+đề\s+nghị)[^;]*(?:;|$)")
    _SIGNATURE = re.compile(rf"(?<!\S)(?:(?:KT|TM|TL|TUQ|Q|PP)\.\s*)?(?:[{_U}&\-]+[,.]?\s+){{1,15}}"
                            rf"\((?:[ĐđKk][^)]{{0,40}})\)(?:\s+[{_U}][{_L}]*){{0,5}}"
                            rf"|(?<!\S)(?:KT|TM|TL|TUQ|Q|PP)\.\s*(?:[{_U}&\-]+[,.]?\s+){{1,15}}"
                            rf"(?:[{_U}][{_L}]+(?:\s+|$)){{1,5}}")
    # Up to the "- Lưu: VT, ..." item that ends most lists; else item by item.
    _RECIPIENTS = re.compile(r"Nơi\s+nhận\s*:.{0,1500}?[-–+•]\s*Lưu\b(?!\s*ý)[^;]{0,80}?(?:[.;](?=\s|$)|$)"
                             r"|Nơi\s+nhận\s*:(?:\s*[-–+•]\s*[^;]{0,200}?(?:[;.](?=\s|$)|$))*")

    def clean(self, text) -> str:
        text = unicodedata.normalize("NFC", text)
        m = self._OPENING_END.search(text)
        if m:
            opening = self._AGENCY.sub(" ", text[:m.start()])
            opening = self._BASES.sub(" ", self._PLACE_DATE.sub(" ", opening))
            text = opening + " " + text[m.start():]
        text = self._RECIPIENTS.sub(" ", self._SIGNATURE.sub(" ", text))
        return self._JUNK.sub(" ", text)

    def annotate(self, text) -> list[tuple[list[str], bool]]:
        """VnCoreNLP's words and named entities (B-..., I-..., I-...): [(syllables, is it a named entity?)]"""
        if self._model is None:
            self._model = self._load_model()
        out = []
        for piece in self._PIECE.findall(text):
            if not self._has_alnum(piece):
                continue
            for sentence in self._model.annotate_text(piece).values():
                previous = "O"
                for w in sentence:
                    syllables, label = self._normalize(w["wordForm"]).split("_"), w["nerLabel"]
                    if label.startswith("I-") and previous != "O":
                        out[-1][0].extend(syllables)
                    else:
                        out.append((syllables, label != "O"))
                    previous = label
        return out

    def join_legal_terms(self, words) -> list[str]:
        """words: list of syllable lists -> terms, where whole words forming a legal term are joined."""
        keys = [self._syllables(" ".join(w)) for w in words]    # cut like the dictionary's terms: đề-pô -> đề - pô
        terms, i = [], 0
        while i < len(words):
            end, key = i + 1, keys[i]
            longest = self._longest.get(key[0], 0) if key else 0
            for j in range(i + 1, len(words)):
                key = key + keys[j]
                if len(key) > longest:
                    break
                if tuple(key) in self._dictionary:
                    end = j + 1
            terms.append(self._join([s for w in words[i:end] for s in w]))
            i = end
        return terms

    def _syllables(self, text) -> list[str]:
        return self._SYLLABLE.findall(self._normalize(text))

    @classmethod
    def _join(cls, syllables) -> str:
        return "_".join(s for s in syllables if cls._has_alnum(s))

    @staticmethod
    def _has_alnum(s):
        return any(map(str.isalnum, s))

    @classmethod
    def _normalize(cls, text):
        return cls._TONE_RE.sub(lambda m: cls._TONE[m.group()], unicodedata.normalize("NFC", text).lower())

    def _load_dictionary(self) -> set[tuple[str, ...]]:
        """Legal terms of two syllables or more, as syllable tuples. A trailing "(trong hoạt động ...)" only says which
        field the term belongs to, so parentheses are removed."""
        import pyarrow.parquet as pq
        names = pq.read_table(self.DICTIONARY, columns=["term_name_vi"])["term_name_vi"].to_pylist()
        terms = (tuple(self._syllables(re.sub(r"\([^)]*\)?", " ", name or ""))) for name in names)
        return {t for t in terms if sum(map(self._has_alnum, t)) > 1}

    @classmethod
    def _load_model(cls):
        import py_vncorenlp
        cwd = os.getcwd()
        try:                                    # VnCoreNLP() changes the working directory and leaves it changed
            return py_vncorenlp.VnCoreNLP(annotators=["wseg", "pos", "ner"], save_dir=cls.MODEL_DIR)
        finally:
            os.chdir(cwd)


class BestStratTerms(LegalTerms):
    """The strategy chosen for vbpl: vi-word merged with LegalTerms:
      1. NFC + junk removal (national title, motto, dash lines)            -- LegalTerms
      2. keep document numbers: the wide capitals form, then num/year/letters in any case
      3. expand legal abbreviations (VI_ABBREV)                             -- ViWordTerms
      4. VnCoreNLP word segmentation + named entities                       -- LegalTerms
      5. join legal terms from the dictionary (longest match)               -- LegalTerms
      6. lowercase, one tone-mark style; drop stopwords, pure numbers, one-character terms -- ViWordTerms"""

    name = "best-strat"
    _CODES = re.compile(LegalTerms._NUMBER.pattern + "|(?i:" + _LEGAL_CODE + ")")
    _ABBREV = ViWordTerms._ABBREV

    def __init__(self):
        super().__init__()
        self._stop = {self._normalize(w) for w in VI_STOPWORDS}

    def __call__(self, text):
        text, terms, done = self.clean(text), [], 0
        for m in self._CODES.finditer(text):
            terms += self._piece_terms(text[done:m.start()])
            terms.append(self._normalize(m.group()))
            done = m.end()
        return terms + self._piece_terms(text[done:])

    def _piece_terms(self, text):
        text = self._ABBREV.sub(lambda m: VI_ABBREV[m.group(1).lower()], text)
        return [t for t in self._segment_terms(text)
                if t not in self._stop and len(t) > 1 and not t.isdigit()]
