# Library for term strategies
import re
from abc import ABC, abstractmethod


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
