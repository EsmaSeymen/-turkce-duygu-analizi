# 💬 Türkçe Duygu Analizi — Klasik ML ile Derin Öğrenmenin Karşılaştırılması

Türkçe ürün yorumu, tweet, film yorumu ve mağaza yorumlarından oluşan **~440.000 örneklik** bir veri seti üzerinde
metinleri **Olumlu / Olumsuz / Nötr** olarak sınıflandıran uçtan uca bir yapay zeka projesi.

- **Klasik makine öğrenmesi:** TF-IDF (kelime + karakter n-gram) ile Naive Bayes, Lojistik Regresyon, Doğrusal SVM
- **Derin öğrenme:** Türkçe önceden eğitilmiş dil modeli **DistilBERTurk** ile ince ayar (fine-tuning)
- **Eleştirel değerlendirme:** kısayol öğrenme (shortcut learning) analizi, kaynaklar arası genelleme testi,
  elle hazırlanmış 34 cümlelik zorlu test seti (olumsuzlama, ironi, günlük dil, karışık duygu)
- **Demo uygulaması:** Streamlit arayüzü (tek metin analizi + açıklanabilirlik, toplu CSV analizi, model başarımı)

> Final projesi — Yapay Zeka dersi. Rapor: [`docs/Proje_Raporu.docx`](docs/Proje_Raporu.docx) ·
> Sunum: [`docs/Sunum.pptx`](docs/Sunum.pptx)

## Sonuçlar (özet)

Aynı 6.000 örneklik katmanlı test alt kümesinde:

| Model | Doğruluk | Makro F1 | Olumsuz F1 | Eğitim (sn, CPU) | Tahmin (ms/örnek) |
|---|---|---|---|---|---|
| Naive Bayes (TF-IDF kelime) | 0.927 | 0.882 | 0.733 | 52 | 0.08 |
| Lojistik Regresyon (TF-IDF kelime+karakter) | 0.955 | 0.925 | 0.822 | 542 | 0.53 |
| Doğrusal SVM (TF-IDF kelime+karakter) | 0.960 | 0.932 | 0.836 | 780 | 0.38 |
| DistilBERTurk (ince ayar) | 0.908 | 0.864 | 0.686 | 4512 | 36.33 |

DistilBERTurk, GPU olmadığı için yalnızca 4.500 dengeli örnekle (verinin ~%1'i) eğitildi.

**Elle yazılmış zorlu test seti (34 cümle):**

| Kategori | LR | DistilBERTurk |
|---|---|---|
| TOPLAM | 53% | 53% |
| gunluk-dil | 83% | 83% |
| ironi | 50% | 17% |
| karisik | 100% | 75% |
| nötr-yorum | 0% | 70% |
| olumsuzlama | 75% | 25% |

**Temel bulgu:** Nötr örneklerin %99,7'si Vikipedi'den geliyor. LR, nötr ürün yorumlarının hiçbirini bilemiyor
(kısayol öğrenme); DistilBERTurk bu kısayola çok daha az bağımlı. Yalnızca ürün yorumlarıyla eğitilen model
tweetlerde makro F1 0,51'e düşüyor (alan kayması).

![Model karşılaştırması](reports/figures/04_model_karsilastirma.png)
![Zorlu test seti](reports/figures/09_zorlu_set.png)
![Uygulama](docs/uygulama_ekran.png)

## Proje yapısı

```
turkce-duygu-analizi/
├── app/app.py                 # Streamlit demo uygulaması
├── src/
│   ├── common.py              # yollar, Türkçe metin temizleme, veri yükleme, sızıntı temizliği
│   ├── eda.py                 # keşifsel veri analizi ve grafikler
│   ├── train_classical.py     # TF-IDF + NB / LR / SVM, kaynaklar arası deney
│   ├── train_bert.py          # DistilBERTurk ince ayarı (PyTorch)
│   ├── predict.py             # model yükleme + tahmin + açıklama (LR katkıları)
│   ├── evaluate.py            # karşılaştırma, zorlu test seti, grafikler
│   └── build_docs.py          # Word raporu ve PowerPoint sunumunu üretir
├── data/challenge_set.csv     # elle hazırlanmış zorlu test seti
├── models/tfidf_lr.joblib     # eğitilmiş lojistik regresyon modeli
├── reports/figures/           # tüm grafikler
├── reports/results/           # metrikler (JSON/CSV) ve eğitim kayıtları
└── docs/                      # rapor (.docx) ve sunum (.pptx)
```

## Kurulum ve çalıştırma

**Windows için en kolay yol:** `baslat.bat` dosyasına çift tıklayın. Sanal ortam yoksa kurar, ardından uygulamayı tarayıcıda açar.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1) Veriyi indir (HuggingFace: winvoker/turkish-sentiment-analysis-dataset)
curl -L -o data/train.parquet "https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
curl -L -o data/test.parquet  "https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"

# 2) Analiz ve eğitim (src klasöründen)
cd src
python eda.py
python train_classical.py     # ~25 dk (CPU)
python train_bert.py          # ~45 dk (CPU) — models/berturk/ oluşturur
python evaluate.py

# 3) Uygulama (proje kökünden)
cd ..
streamlit run app/app.py
```

`models/berturk/` dosyası boyutu nedeniyle (~270 MB) depoya eklenmedi; `train_bert.py` ile yeniden üretilebilir.
Bu klasör yoksa uygulama yalnızca Lojistik Regresyon modeliyle çalışır.

## Veri seti

[winvoker/turkish-sentiment-analysis-dataset](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset)
(CC BY-SA 4.0). Kaynaklar: ürün yorumları, HUMIR film yorumları, tweetler, mağaza yorumları ve Vikipedi cümleleri.

## Etik ve sınırlılıklar

Nötr sınıfının neredeyse tamamı Vikipedi cümlelerinden geldiği için modeller "nötr"ü büyük ölçüde
"ansiklopedik dil" olarak öğrenir. İroni ve alaycılık hâlâ zordur ve model başka alanlara (ör. tweetler) zayıf genelleşir.
Bu araç bireyler hakkında otomatik karar vermek için değil, **toplu eğilimleri izlemek için bir karar destek aracı**
olarak tasarlanmıştır. Ayrıntılar raporda yer alıyor.
