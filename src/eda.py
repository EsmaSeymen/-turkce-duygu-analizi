"""Keşifsel veri analizi: dağılım grafikleri ve özet istatistikler."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common import DATA, FIG, LABELS_TR, RESULTS, load_splits

sns.set_theme(style="whitegrid", font_scale=1.05)
PALETTE = {"Olumsuz": "#d1495b", "Nötr": "#8d99ae", "Olumlu": "#2a9d8f"}


def main():
    raw_tr = pd.read_parquet(DATA / "train.parquet")
    raw_te = pd.read_parquet(DATA / "test.parquet")
    train, test = load_splits()
    for df in (train, test):
        df["etiket"] = df["label"].map(LABELS_TR)
        df["uzunluk"] = df["clean"].str.split().str.len()

    stats = {
        "ham_egitim": len(raw_tr), "ham_test": len(raw_te),
        "temiz_egitim": len(train), "temiz_test": len(test),
        "cikarilan_tekrar_veya_bos_egitim": len(raw_tr) - len(train),
        "cikarilan_sizinti_veya_tekrar_test": len(raw_te) - len(test),
        "egitim_etiket": train["etiket"].value_counts().to_dict(),
        "test_etiket": test["etiket"].value_counts().to_dict(),
        "kaynak_etiket": pd.crosstab(train["dataset"], train["etiket"]).to_dict(),
        "medyan_kelime": float(train["uzunluk"].median()),
    }
    (RESULTS / "eda_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1) Sınıf dağılımı
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["Olumsuz", "Nötr", "Olumlu"]
    sns.countplot(data=train, x="etiket", order=order, hue="etiket", palette=PALETTE, legend=False, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="{:,.0f}")
    ax.set(title="Eğitim seti sınıf dağılımı", xlabel="", ylabel="Örnek sayısı")
    fig.tight_layout(); fig.savefig(FIG / "01_sinif_dagilimi.png", dpi=160); plt.close(fig)

    # 2) Kaynak × etiket (kısayol öğrenme riskinin kanıtı)
    ct = pd.crosstab(train["dataset"], train["etiket"])[order]
    fig, ax = plt.subplots(figsize=(7, 4))
    ct.plot(kind="barh", stacked=True, color=[PALETTE[o] for o in order], ax=ax)
    ax.set(title="Veri kaynağına göre etiketler", xlabel="Örnek sayısı", ylabel="Kaynak")
    ax.legend(title="")
    fig.tight_layout(); fig.savefig(FIG / "02_kaynak_etiket.png", dpi=160); plt.close(fig)

    # 3) Metin uzunluğu
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=train[train["uzunluk"] < 80], x="uzunluk", hue="etiket", hue_order=order,
                 palette=PALETTE, bins=40, element="step", stat="density", common_norm=False, ax=ax)
    ax.set(title="Kelime sayısı dağılımı (sınıf içi yoğunluk)", xlabel="Kelime sayısı", ylabel="Yoğunluk")
    fig.tight_layout(); fig.savefig(FIG / "03_uzunluk.png", dpi=160); plt.close(fig)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
