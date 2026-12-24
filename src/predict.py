"""Eğitilmiş modelleri yükleyip tahmin yapan ortak arayüz (uygulama ve değerlendirme kullanır)."""
from __future__ import annotations

import joblib
import numpy as np

from common import LABELS, MODELS, clean_text


class LRModel:
    name = "TF-IDF + Lojistik Regresyon"

    def __init__(self):
        self.pipe = joblib.load(MODELS / "tfidf_lr.joblib")
        self.classes = list(self.pipe.classes_)

    def proba(self, texts: list[str]) -> np.ndarray:
        p = self.pipe.predict_proba([clean_text(t) for t in texts])
        return p[:, [self.classes.index(l) for l in LABELS]]

    def explain(self, text: str, k: int = 8) -> list[tuple[str, float]]:
        """Tahmin edilen sınıfa en çok katkı veren kelime/karakter n-gramları."""
        tfidf, clf = self.pipe.named_steps["tfidf"], self.pipe.named_steps["clf"]
        x = tfidf.transform([clean_text(text)])
        c = int(np.argmax(clf.predict_proba(x)))
        contrib = x.multiply(clf.coef_[c]).tocsr()
        names = tfidf.get_feature_names_out()
        items = sorted(zip(contrib.indices, contrib.data), key=lambda t: -abs(t[1]))
        out = []
        for i, v in items:
            n = names[i].split("__", 1)[-1]
            if names[i].startswith("kelime"):
                out.append((n, float(v)))
            if len(out) >= k:
                break
        return out


class BertModel:
    name = "DistilBERTurk (ince ayar)"

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        path = MODELS / "berturk"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def proba(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self.tok(texts[i:i + 32], truncation=True, max_length=48, padding=True, return_tensors="pt")
                out.append(self.torch.softmax(self.model(**enc).logits, -1).numpy())
        return np.concatenate(out)


def available_models():
    models = {}
    if (MODELS / "tfidf_lr.joblib").exists():
        models["lr"] = LRModel()
    if (MODELS / "berturk" / "config.json").exists():
        models["bert"] = BertModel()
    return models
