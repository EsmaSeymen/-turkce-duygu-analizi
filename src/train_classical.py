"""Klasik makine öğrenmesi modelleri: TF-IDF + (Lojistik Regresyon, Doğrusal SVM, Naive Bayes).

Çıktılar: models/tfidf_lr.joblib, reports/results/classical_*.json, karışıklık matrisleri.
"""
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from common import FIG, LABELS, LABELS_TR, MODELS, RESULTS, SEED, eval_subset, load_splits


def features():
    return FeatureUnion([
        ("kelime", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                   sublinear_tf=True, lowercase=False)),
        ("karakter", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                     max_features=200_000, sublinear_tf=True, lowercase=False)),
    ])


def models():
    return {
        "Naive Bayes (TF-IDF kelime)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                      sublinear_tf=True, lowercase=False)),
            ("clf", ComplementNB(alpha=0.3)),
        ]),
        "Lojistik Regresyon (TF-IDF kelime+karakter)": Pipeline([
            ("tfidf", features()),
            ("clf", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")),
        ]),
        "Doğrusal SVM (TF-IDF kelime+karakter)": Pipeline([
            ("tfidf", features()),
            ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=SEED)),
        ]),
    }


def evaluate(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "per_class": classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
    }


def plot_cm(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS, normalize="true")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=[LABELS_TR[l] for l in LABELS]).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set(title=title, xlabel="Tahmin", ylabel="Gerçek")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    train, test = load_splits()
    sub = eval_subset(test)
    sub.to_parquet(RESULTS / "eval_subset.parquet")
    results = {}
    for name, pipe in models().items():
        t0 = time.time()
        pipe.fit(train["clean"], train["label"])
        fit_s = time.time() - t0
        t0 = time.time()
        pred_full = pipe.predict(test["clean"])
        pred_ms = (time.time() - t0) / len(test) * 1000
        pred_sub = pipe.predict(sub["clean"])
        results[name] = {
            "egitim_suresi_sn": round(fit_s, 1),
            "tahmin_ms_ornek": round(pred_ms, 4),
            "tam_test": evaluate(test["label"], pred_full),
            "alt_kume_test": evaluate(sub["label"], pred_sub),
        }
        print(f"{name}: acc={results[name]['tam_test']['accuracy']} "
              f"macroF1={results[name]['tam_test']['macro_f1']} ({fit_s:.0f} sn)")
        if name.startswith("Lojistik"):
            joblib.dump(pipe, MODELS / "tfidf_lr.joblib", compress=3)
            plot_cm(test["label"], pred_full, "Lojistik Regresyon", FIG / "05_cm_lr.png")
            # Her veri kaynağı için ayrı başarım (kaynak bazlı hata analizi)
            test = test.assign(pred=pred_full)
            results[name]["kaynak_bazli"] = {
                k: {"n": len(g), "accuracy": round(accuracy_score(g["label"], g["pred"]), 4)}
                for k, g in test.groupby("dataset")
            }
    (RESULTS / "classical_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Kaynaklar arası genelleme: yalnızca ürün yorumlarıyla eğit, diğer kaynaklarda test et (ikili)
    cross = {}
    pn_tr = train[train["label"] != "Notr"]
    pn_te = test[test["label"] != "Notr"]
    src_train = pn_tr[pn_tr["dataset"] == "urun_yorumlari"]
    pipe = Pipeline([("tfidf", features()),
                     ("clf", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"))])
    pipe.fit(src_train["clean"], src_train["label"])
    for k, g in pn_te.groupby("dataset"):
        p = pipe.predict(g["clean"])
        cross[k] = {"n": len(g), "accuracy": round(accuracy_score(g["label"], p), 4),
                    "macro_f1": round(f1_score(g["label"], p, average="macro"), 4)}
    (RESULTS / "cross_domain.json").write_text(json.dumps(cross, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Kaynaklar arası:", cross)


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
