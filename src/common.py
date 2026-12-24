"""Ortak yardımcılar: yollar, Türkçe metin temizleme, veri yükleme."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
FIG = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"
for p in (MODELS, FIG, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

LABELS = ["Negative", "Notr", "Positive"]
LABELS_TR = {"Negative": "Olumsuz", "Notr": "Nötr", "Positive": "Olumlu"}
SEED = 42

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_SPACE = re.compile(r"\s+")


def tr_lower(text: str) -> str:
    """Türkçe'ye uygun küçük harf: 'I'→'ı', 'İ'→'i' (str.lower bunu yanlış yapar)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def clean_text(text: str) -> str:
    text = _URL.sub(" <url> ", str(text))
    text = _MENTION.sub(" <kullanici> ", text)
    text = tr_lower(text)
    return _SPACE.sub(" ", text).strip()


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ham veriyi yükler; boş/tekrarlı satırları ve train-test sızıntısını temizler."""
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    for df in (train, test):
        df["clean"] = df["text"].map(clean_text)
    train = train[train["clean"].str.len() > 2].drop_duplicates("clean")
    test = test[test["clean"].str.len() > 2].drop_duplicates("clean")
    # Sızıntı: test setinde, eğitimde birebir bulunan metinleri çıkar
    test = test[~test["clean"].isin(set(train["clean"]))]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def eval_subset(test: pd.DataFrame, n: int = 6000) -> pd.DataFrame:
    """Tüm modellerin adil karşılaştırılması için sabit, katmanlı test alt kümesi."""
    frac = n / len(test)
    return test.groupby("label").sample(frac=frac, random_state=SEED).reset_index(drop=True)
