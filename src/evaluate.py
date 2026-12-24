"""Karşılaştırmalı değerlendirme: model başarımları, zorlu test seti, kaynaklar arası genelleme, grafikler."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import DATA, FIG, LABELS, LABELS_TR, RESULTS
from predict import available_models

sns.set_theme(style="whitegrid", font_scale=1.05)


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    classical, bert = load("classical_results.json"), load("bert_results.json")

    # 1) Model karşılaştırma tablosu (hepsi aynı 6.000 örneklik test alt kümesinde)
    rows = []
    for name, r in {**classical, **bert}.items():
        s = r["alt_kume_test"]
        rows.append({"Model": name, "Doğruluk": s["accuracy"], "Makro F1": s["macro_f1"],
                     "Olumsuz F1": round(s["per_class"]["Negative"]["f1-score"], 4),
                     "Nötr F1": round(s["per_class"]["Notr"]["f1-score"], 4),
                     "Olumlu F1": round(s["per_class"]["Positive"]["f1-score"], 4),
                     "Eğitim süresi (sn)": r["egitim_suresi_sn"],
                     "Tahmin (ms/örnek)": r["tahmin_ms_ornek"]})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "model_karsilastirma.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    m = table.melt(id_vars="Model", value_vars=["Doğruluk", "Makro F1", "Olumsuz F1"])
    sns.barplot(data=m, y="Model", x="value", hue="variable", palette="viridis", ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    ax.set(xlim=(0.5, 1.05), xlabel="Skor", ylabel="", title="Model karşılaştırması (6.000 örneklik test alt kümesi)")
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "04_model_karsilastirma.png", dpi=160); plt.close(fig)

    # 2) Kaynaklar arası genelleme (ürün yorumuyla eğitilen ikili model)
    cross = load("cross_domain.json")
    if cross:
        d = pd.DataFrame(cross).T.reset_index(names="Kaynak").sort_values("macro_f1")
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        sns.barplot(data=d, x="macro_f1", y="Kaynak", color="#457b9d", ax=ax)
        ax.bar_label(ax.containers[0], fmt="%.3f", padding=2)
        ax.set(xlim=(0, 1.08), xlabel="Makro F1", ylabel="",
               title="Yalnızca ürün yorumlarıyla eğitilen model\ndiğer kaynaklarda (olumlu/olumsuz)")
        fig.tight_layout(); fig.savefig(FIG / "07_kaynaklar_arasi.png", dpi=160); plt.close(fig)

    # 3) BERT kayıp eğrisi
    if bert:
        curve = next(iter(bert.values()))["kayip_egrisi"]
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.plot(np.arange(1, len(curve) + 1) * 20, curve, marker="o", ms=3, color="#e76f51")
        ax.set(xlabel="Eğitim adımı", ylabel="Kayıp (cross-entropy)", title="DistilBERTurk ince ayar kayıp eğrisi")
        fig.tight_layout(); fig.savefig(FIG / "08_bert_kayip.png", dpi=160); plt.close(fig)

    # 4) Zorlu (elle hazırlanmış) test seti
    ch = pd.read_csv(DATA / "challenge_set.csv")
    models = available_models()
    out, per_cat = ch.copy(), []
    for key, mdl in models.items():
        out[mdl.name] = [LABELS[i] for i in mdl.proba(ch["text"].tolist()).argmax(1)]
        acc = (out[mdl.name] == out["label"]).groupby(out["kategori"]).mean()
        per_cat += [{"Model": mdl.name, "Kategori": k, "Doğruluk": v} for k, v in acc.items()]
        per_cat.append({"Model": mdl.name, "Kategori": "TOPLAM", "Doğruluk": (out[mdl.name] == out["label"]).mean()})
    out.to_csv(RESULTS / "zorlu_set_tahminler.csv", index=False, encoding="utf-8-sig")
    pc = pd.DataFrame(per_cat)
    pc.to_csv(RESULTS / "zorlu_set_ozet.csv", index=False, encoding="utf-8-sig")
    print(pc.pivot(index="Kategori", columns="Model", values="Doğruluk").round(3))
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=pc, x="Kategori", y="Doğruluk", hue="Model", palette=["#457b9d", "#e76f51"], ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set(ylim=(0, 1.1), xlabel="", title="Zorlu test seti (34 elle yazılmış cümle)")
    ax.legend(title="", loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "09_zorlu_set.png", dpi=160); plt.close(fig)

    # 5) Lojistik regresyonun sınıf başına en belirleyici kelimeleri
    if "lr" in models:
        pipe = models["lr"].pipe
        tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
        names = tfidf.get_feature_names_out()
        word_idx = np.array([i for i, n in enumerate(names) if n.startswith("kelime__")])
        tops = {}
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        for ax, (ci, cls) in zip(axes, enumerate(clf.classes_)):
            w = clf.coef_[ci][word_idx]
            best = word_idx[np.argsort(w)[-12:]]
            tops[cls] = [names[i].split("__")[1] for i in best[::-1]]
            ax.barh([names[i].split("__")[1] for i in best], clf.coef_[ci][best], color="#2a9d8f")
            ax.set_title(LABELS_TR[cls])
        fig.suptitle("Lojistik regresyon: sınıf başına en belirleyici kelimeler")
        fig.tight_layout(); fig.savefig(FIG / "10_belirleyici_kelimeler.png", dpi=160); plt.close(fig)
        (RESULTS / "belirleyici_kelimeler.json").write_text(json.dumps(tops, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
