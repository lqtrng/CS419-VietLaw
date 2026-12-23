# Library for term strategies
import re
import unicodedata
from abc import ABC, abstractmethod

from terms.vi_stopwords import VI_ABBREV, VI_STOPWORDS


# Matches Vietnamese legal document codes such as 100/2019/nđ-cp, 01/2009/tt-bnn
_LEGAL_CODE = r"\d+/\d{4}/[^\W\d_][^\W_]*(?:-[^\W_]+)*"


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
        masked = self._CODE.sub(_mask, norm)
        expanded = self._ABBREV.sub(lambda m: VI_ABBREV[m.group(1).lower()], masked)
        segmented = self._tokenize(expanded).lower()
        out = []
        for w in self._TOKEN.findall(segmented):
            w = codes.get(w, w)
            if w not in VI_STOPWORDS and len(w) > 1 and not w.isdigit():
                out.append(w)
        return out
