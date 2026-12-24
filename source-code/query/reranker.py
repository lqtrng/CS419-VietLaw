# Cross-encoder reranker: reads the query and one passage together and returns one relevance score
from download_models import model_path


class CrossReranker:
    """BAAI/bge-reranker-v2-m3 (built on bge-m3, multilingual). Slow, so it only sees the top documents of a ranking."""

    name = "bge-reranker-v2-m3"

    def __init__(self, path=None, max_length=1024, batch_size=32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        path = path or model_path(self.name)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).eval().to(self.device)
        self.model = model.half() if self.device == "cuda" else model.float()
        self.max_length, self.batch_size = max_length, batch_size

    def score(self, query, passages) -> list[float]:
        """Relevance in (0, 1) of each passage to the query."""
        torch = self.torch
        order = sorted(range(len(passages)), key=lambda i: -len(passages[i]))
        out = [0.0] * len(passages)
        for b in range(0, len(order), self.batch_size):
            ids = order[b:b + self.batch_size]
            enc = self.tokenizer([query] * len(ids), [passages[i] for i in ids], padding=True,
                                 truncation="only_second", max_length=self.max_length,
                                 return_tensors="pt").to(self.device)
            with torch.inference_mode():
                scores = torch.sigmoid(self.model(**enc).logits.view(-1).double()).cpu().tolist()
            for i, s in zip(ids, scores):
                out[i] = s
        return out
