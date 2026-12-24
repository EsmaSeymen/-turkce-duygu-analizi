"""Türkçe Duygu Analizi — Streamlit demo uygulaması.

Çalıştırma:  streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import FIG, LABELS, LABELS_TR, RESULTS  # noqa: E402
from predict import available_models  # noqa: E402

st.set_page_config(page_title="Türkçe Duygu Analizi", page_icon="💬", layout="wide")
COLORS = {"Olumsuz": "#d1495b", "Nötr": "#8d99ae", "Olumlu": "#2a9d8f"}


@st.cache_resource(show_spinner="Modeller yükleniyor…")
def get_models():
    return available_models()


models = get_models()
if not models:
    st.error("Eğitilmiş model bulunamadı. Önce `python src/train_classical.py` çalıştırın.")
    st.stop()

st.title("💬 Türkçe Duygu Analizi")
st.caption("Klasik makine öğrenmesi (TF-IDF + Lojistik Regresyon) ile derin öğrenme (DistilBERTurk) karşılaştırması")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Tek metin", "📄 Toplu analiz (CSV)", "📊 Model başarımı", "⚠️ Sınırlılıklar"])

with tab1:
    examples = ["Kargo çok hızlı geldi, ürün harika, herkese tavsiye ederim!",
                "Üç gün kullandım ve bozuldu, param çöpe gitti.",
                "Ürün salı günü kargoya verildi.",
                "Harika! Üç günde bozuldu."]
    pick = st.selectbox("Örnek seç ya da aşağıya kendi metnini yaz:", ["—"] + examples)
    text = st.text_area("Metin", value="" if pick == "—" else pick, height=110,
                        placeholder="Bir ürün yorumu, tweet ya da film yorumu yazın…")
    if st.button("Analiz et", type="primary") and text.strip():
        cols = st.columns(len(models))
        for col, (key, m) in zip(cols, models.items()):
            p = m.proba([text])[0]
            best = LABELS_TR[LABELS[p.argmax()]]
            with col:
                st.subheader(m.name)
                st.markdown(f"<h3 style='color:{COLORS[best]}'>{best} · %{p.max()*100:.1f}</h3>",
                            unsafe_allow_html=True)
                st.bar_chart(pd.DataFrame({"Olasılık": p}, index=[LABELS_TR[l] for l in LABELS]),
                             horizontal=True, height=170)
                if p.max() < 0.6:
                    st.warning("Model emin değil: sonucu dikkatle yorumlayın.")
                if key == "lr":
                    exp = m.explain(text)
                    if exp:
                        st.markdown("**Kararı en çok etkileyen ifadeler** (pozitif = tahmini destekler):")
                        st.dataframe(pd.DataFrame(exp, columns=["İfade", "Katkı"]).round(3),
                                     hide_index=True, use_container_width=True)

with tab2:
    st.write("Bir `text` sütunu içeren CSV yükleyin; her satır için duygu tahmini yapılır.")
    up = st.file_uploader("CSV dosyası", type="csv")
    key = st.radio("Model", list(models), format_func=lambda k: models[k].name, horizontal=True)
    if up:
        df = pd.read_csv(up)
        if "text" not in df.columns:
            st.error("CSV dosyasında `text` sütunu yok.")
        else:
            df = df.head(5000)
            p = models[key].proba(df["text"].astype(str).tolist())
            df["tahmin"] = [LABELS_TR[LABELS[i]] for i in p.argmax(1)]
            df["guven"] = p.max(1).round(3)
            c1, c2 = st.columns([1, 2])
            with c1:
                st.bar_chart(df["tahmin"].value_counts())
            with c2:
                st.dataframe(df, use_container_width=True, height=320)
            st.download_button("Sonuçları indir", df.to_csv(index=False).encode("utf-8-sig"),
                               "duygu_tahminleri.csv", "text/csv")

with tab3:
    p = RESULTS / "model_karsilastirma.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p), hide_index=True, use_container_width=True)
    for f, cap in [("04_model_karsilastirma.png", "Model karşılaştırması"),
                   ("09_zorlu_set.png", "Zorlu test seti"),
                   ("07_kaynaklar_arasi.png", "Kaynaklar arası genelleme"),
                   ("05_cm_lr.png", "Karışıklık matrisi — Lojistik Regresyon"),
                   ("06_cm_bert.png", "Karışıklık matrisi — DistilBERTurk")]:
        if (FIG / f).exists():
            st.image(str(FIG / f), caption=cap, width=640)

with tab4:
    st.markdown("""
- **Nötr sınıfı neredeyse tamamen Vikipedi cümlelerinden oluşuyor.** Model "nötr"ü çoğu zaman
  "ansiklopedik dil" olarak öğreniyor; nötr bir ürün yorumunu (ör. *"Kargo salı günü geldi."*) yanlış sınıflandırabilir.
- **İroni ve alay** modeller için hâlâ zor: *"Harika! Üç günde bozuldu."*
- **Veri dengesiz:** Olumlu yorumlar, olumsuzlardan yaklaşık 4,6 kat fazla.
- **Alan kayması:** Ürün yorumlarıyla eğitilen model tweet ve film yorumlarında daha düşük başarım gösteriyor.
- Bu araç **karar desteği** içindir; bireyler hakkında otomatik ve tek başına karar vermek için kullanılmamalıdır.
""")
