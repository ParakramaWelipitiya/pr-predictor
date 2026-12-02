import pickle, re
from .config import PROC

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
THRESH = {"vader": 0.05, "transformer": 0.25}
_URL = re.compile(r"https?://\S+")
_CODE = re.compile(r"```.*?```", re.S)
_QUOTE = re.compile(r"^>.*$", re.M)


def clean_text(t):
    t = _CODE.sub(" ", t or "")
    t = _QUOTE.sub(" ", t)
    t = _URL.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()[:1000]


def label(score, method):
    thr = THRESH[method]
    return "positive" if score > thr else "negative" if score < -thr else "neutral"


def collect_texts(records):
    out = []
    for pr in records:
        for r in (pr.get("reviews") or {}).get("nodes", []):
            if not r:
                continue
            out.append(r.get("body") or "")
            out += [(c or {}).get("body") or "" for c in (r.get("comments") or {}).get("nodes", [])]
        out += [(c or {}).get("body") or "" for c in (pr.get("comments") or {}).get("nodes", [])]
    return [t for t in out if t]


class Scorer:
    def __init__(self, method="vader"):
        self.method = method
        self.path = PROC / f"sent_{method}.pkl"
        self.cache = pickle.load(open(self.path, "rb")) if self.path.exists() else {}
        self._vader = None
        self._pipe = None

    def _load(self):
        if self.method == "vader" and self._vader is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader = SentimentIntensityAnalyzer()
        if self.method == "transformer" and self._pipe is None:
            try:
                from transformers import pipeline
            except ImportError:
                raise RuntimeError("Transformer sentiment needs:  pip install torch transformers")
            self._pipe = pipeline("sentiment-analysis", model=MODEL, top_k=None,
                                  truncation=True, max_length=256)

    def _compute(self, texts):
        self._load()
        if self.method == "vader":
            return [self._vader.polarity_scores(t)["compound"] for t in texts]
        out = []
        for i in range(0, len(texts), 32):
            for res in self._pipe(texts[i:i + 32]):
                d = {x["label"].lower(): x["score"] for x in res}
                out.append(d.get("positive", 0.0) - d.get("negative", 0.0))
        return out

    def warm(self, texts, progress=None):
        todo = sorted({clean_text(t) for t in texts} - set(self.cache) - {""})
        step = 256
        for i in range(0, len(todo), step):
            chunk = todo[i:i + step]
            for t, s in zip(chunk, self._compute(chunk)):
                self.cache[t] = s
            if progress:
                progress(min(1.0, (i + step) / max(1, len(todo))),
                         f"Scoring sentiment ({self.method}): {min(i + step, len(todo))}/{len(todo)}")
        if todo:
            self.save()

    def score(self, text):
        t = clean_text(text)
        if not t:
            return None
        if t not in self.cache:
            self.cache[t] = self._compute([t])[0]
        return self.cache[t]

    def save(self):
        pickle.dump(self.cache, open(self.path, "wb"))
