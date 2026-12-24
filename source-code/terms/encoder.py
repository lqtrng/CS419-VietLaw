# Dense counterpart of terms.py: text -> passages -> vectors
import re
import unicodedata

import numpy as np

from download_models import model_path

# Heading of a legal article, e.g. "Điều 232. Xác lập quyền sở hữu ..."
_ARTICLE = re.compile(r"Điều\s+(\d+)[a-zđ]?\s*[.:]\s")


def article_starts(text) -> list[int]:
    """Offsets of the article headings. The corpus has no line breaks, so "Điều 5." may also be a cross reference
    or an article quoted by an amending law. A heading must continue the numbering (up to 2 missing numbers),
    or restart it at 1 (a regulation attached to a decision), and must not follow an opening quote."""
    out, last = [], 0
    for m in _ARTICLE.finditer(text):
        n = int(m[1])
        if text[:m.start()].rstrip()[-1:] in ("“", '"'):
            continue
        if last < n <= last + 3 or (n == 1 and last > 0):
            out.append(m.start())
            last = n
    return out


class BGEM3Encoder:
    """BAAI/bge-m3, dense vectors only: the L2-normalized [CLS] state (1024 dims), so dot product = cosine.
    One model for English and Vietnamese. It reads raw text: no stemming, no word segmentation, no query prefix."""

    name = "bge-m3"

    def __init__(self, path=None, max_length=1024, batch_size=32, max_words=600, overlap=60, title_words=40):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        path = path or model_path(self.name)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path).eval().to(self.device)
        self.model = model.half() if self.device == "cuda" else model.float()
        self.max_length, self.batch_size = max_length, batch_size
        self.max_words, self.overlap, self.title_words = max_words, overlap, title_words

    @staticmethod
    def normalize(text) -> str:
        return unicodedata.normalize("NFC", text)

    def split(self, text) -> list[tuple[int, int]]:
        """(start, end) offsets of the passages of a normalized text: one per article (the part before Điều 1 is
        one more), long ones cut into windows of max_words words sharing overlap words. A text without
        articles (Cranfield) is one passage unless it is longer than max_words."""
        cuts = sorted({0, *article_starts(text), len(text)})
        spans = []
        for a, b in zip(cuts, cuts[1:]):
            words = [m.span() for m in re.finditer(r"\S+", text[a:b])]
            i = 0
            while i < len(words):
                j = min(i + self.max_words, len(words))
                spans.append((a + words[i][0], a + words[j - 1][1]))
                if j == len(words):
                    break
                i = j - self.overlap
        return spans or [(0, len(text))]

    def passage(self, text, start, end) -> str:
        """The passage as the models read it: the document's first sentence (its title) in front of the article."""
        if start == 0:
            return text[start:end]
        title = " ".join(text[:1000].split(". ", 1)[0].split()[:self.title_words])
        return f"{title}. {text[start:end]}"

    def encode(self, texts, log=False) -> np.ndarray:
        """float32 matrix, one row per text. Batches are taken in length order to waste little padding."""
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out = None
        for b in range(0, len(order), self.batch_size):
            ids = order[b:b + self.batch_size]
            enc = self.tokenizer([texts[i] for i in ids], padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                cls = self.model(**enc).last_hidden_state[:, 0].float()
                vec = torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((len(texts), vec.shape[1]), dtype=np.float32)
            out[ids] = vec
            if log and (b // self.batch_size) % 100 == 0:
                print(f"  encoded {b + len(ids)}/{len(texts)} passages", flush=True)
        return out
