"""Proje raporunu (docs/Proje_Raporu.docx) ve sunumu (docs/Sunum.pptx) sonuç dosyalarından üretir."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches
from pptx.util import Pt as PPt

from common import FIG, RESULTS, ROOT

DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)
REPO = "https://github.com/EsmaSeymen/-turkce-duygu-analizi"
AUTHOR = "[Ad Soyad]"
STUDENT_NO = "[Öğrenci No]"
COURSE = "Yapay Zeka — Final Projesi"

J = lambda n: json.loads((RESULTS / n).read_text(encoding="utf-8"))
eda, cl, cross = J("eda_stats.json"), J("classical_results.json"), J("cross_domain.json")
bert = J("bert_results.json") if (RESULTS / "bert_results.json").exists() else {}
table = pd.read_csv(RESULTS / "model_karsilastirma.csv")
chal = pd.read_csv(RESULTS / "zorlu_set_ozet.csv")
words = J("belirleyici_kelimeler.json")

LR = "Lojistik Regresyon (TF-IDF kelime+karakter)"
SVM = "Doğrusal SVM (TF-IDF kelime+karakter)"
NB = "Naive Bayes (TF-IDF kelime)"
BN = "DistilBERTurk (ince ayar)"
B = bert.get(BN, {})
sub = lambda m: (cl.get(m) or bert.get(m))["alt_kume_test"]
f3 = lambda x: f"{x:.3f}".replace(".", ",")
pct = lambda x: f"%{x*100:.1f}".replace(".", ",")
num = lambda x: f"{x:,}".replace(",", ".")
ch = lambda model, cat: float(chal[(chal.Model == model) & (chal.Kategori == cat)]["Doğruluk"].iloc[0])
LRN, BNN = "TF-IDF + Lojistik Regresyon", "DistilBERTurk (ince ayar)"

best_sub = max(table.itertuples(), key=lambda r: r[3])  # makro F1'e göre
bert_f1, svm_f1, lr_f1 = sub(BN)["macro_f1"] if B else 0, sub(SVM)["macro_f1"], sub(LR)["macro_f1"]
bert_neg = sub(BN)["per_class"]["Negative"]["f1-score"] if B else 0
lr_neg = sub(LR)["per_class"]["Negative"]["f1-score"]


# ============================================================== RAPOR (DOCX)
def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def build_report():
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.3))
    st = doc.styles
    st["Normal"].font.name = "Calibri"; st["Normal"].font.size = Pt(11)
    st["Normal"].paragraph_format.space_after = Pt(6)
    st["Normal"].paragraph_format.line_spacing = 1.15
    for lvl, size in ((1, 16), (2, 13)):
        h = st[f"Heading {lvl}"]
        h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True
        h.font.color.rgb = RGBColor(0x1D, 0x3D, 0x5C)
        h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
        h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True
        rpr = h.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts")) or OxmlElement("w:rFonts")
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(a), "Calibri")
        rpr.append(fonts)

    P = lambda text="", **kw: para(doc, text, **kw)
    H1 = lambda t: doc.add_heading(t, level=1)
    H2 = lambda t: doc.add_heading(t, level=2)

    def bullets(items):
        for it in items:
            p = doc.add_paragraph(style="List Bullet")
            rich(p, it)

    def figure(name, caption, width=15.0):
        if not (FIG / name).exists():
            return
        doc.add_picture(str(FIG / name), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
        c = doc.add_paragraph(caption); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in c.runs:
            r.italic = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    def grid(header, rows, widths):
        t = doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]; c.text = ""
            r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); shade(c, "1D3D5C")
        for k, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(9.5)
                if k % 2:
                    shade(cells[i], "EEF3F7")
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
        doc.add_paragraph()

    # ---- Kapak
    for _ in range(5):
        doc.add_paragraph()
    for text, size, bold in [(COURSE, 14, False), ("TÜRKÇE DUYGU ANALİZİ", 26, True),
                             ("Klasik Makine Öğrenmesi ile Derin Öğrenmenin\nKarşılaştırılması ve Eleştirel Değerlendirmesi", 14, False)]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold; r.font.color.rgb = RGBColor(0x1D, 0x3D, 0x5C)
    for _ in range(8):
        doc.add_paragraph()
    for text in (f"Hazırlayan: {AUTHOR}", f"Öğrenci No: {STUDENT_NO}", "Aralık 2026", f"GitHub: {REPO}"):
        p = doc.add_paragraph(text); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # ---- Özet
    H1("Özet")
    P(f"Bu projede Türkçe metinleri **olumlu, olumsuz ve nötr** olarak sınıflandıran uçtan uca bir duygu analizi sistemi "
      f"geliştirildi. Yaklaşık {num(eda['temiz_egitim'])} eğitim ve {num(eda['temiz_test'])} test örneğinden oluşan, "
      f"herkese açık bir Türkçe veri seti kullanıldı. TF-IDF öznitelikleriyle üç klasik makine öğrenmesi modeli "
      f"(Naive Bayes, Lojistik Regresyon, Doğrusal SVM) ve bir derin öğrenme modeli (Türkçe önceden eğitilmiş "
      f"DistilBERTurk) eğitilerek aynı test kümesinde karşılaştırıldı. En iyi makro F1 skoru "
      f"**{f3(best_sub[3])}** ile {best_sub[1]} modelinde elde edildi. Bunun yanında, yüksek skorların arkasındaki "
      f"veri kaynaklı bir **kısayol öğrenme** sorunu ortaya çıkarıldı: nötr sınıfının %99,7'si Vikipedi cümlelerinden "
      f"oluşuyor. Elle hazırlanan 34 cümlelik zorlu test setinde ve kaynaklar arası genelleme deneyinde başarımın belirgin "
      f"biçimde düştüğü gösterildi. Modeller açıklanabilirlik özellikli bir Streamlit uygulamasıyla kullanıcıya sunuldu.")
    P("**Anahtar kelimeler:** duygu analizi, doğal dil işleme, Türkçe, TF-IDF, lojistik regresyon, BERT, "
      "ince ayar, kısayol öğrenme, yapay zeka etiği")

    # ---- 1 Amaç
    H1("1. Projenin Amacı")
    P("Çevrim içi ürün yorumları, sosyal medya paylaşımları ve film eleştirileri; işletmeler, kamu kurumları ve "
      "araştırmacılar için değerli bir geri bildirim kaynağıdır. Ancak bu metinlerin sayısı elle okunamayacak kadar "
      "fazladır. Duygu analizi, bir metnin taşıdığı duygusal yönü otomatik olarak belirleyerek bu sorunu çözmeyi hedefler.")
    P("Projenin amaçları:")
    bullets([
        "Türkçe metinler için **çalışan, kullanılabilir** bir duygu sınıflandırma sistemi geliştirmek,",
        "Klasik makine öğrenmesi (TF-IDF + doğrusal modeller) ile derin öğrenmeyi (önceden eğitilmiş Türkçe BERT) "
        "**doğruluk, hız ve maliyet** açısından karşılaştırmak,",
        "Yüksek test skorlarının **gerçek dünyadaki başarımı ne kadar yansıttığını** eleştirel olarak sınamak "
        "(kısayol öğrenme, alan kayması, ironi),",
        "Sonuçları açıklanabilir bir arayüzle sunmak ve sistemin **etik yönlerini ve sınırlılıklarını** belgelemek.",
    ])
    P("Türkçe sondan eklemeli (aglutinatif) bir dildir: tek bir kelime kökü onlarca farklı biçim alabilir "
      "(ör. *beğen-me-di-m*, *beğen-me-yecek-ler*). Olumsuzluk eki (-me/-ma) kelimenin içine gömülüdür. Bu nedenle "
      "İngilizce için tasarlanmış basit yaklaşımlar Türkçede doğrudan iyi sonuç vermeyebilir. Bu durum, projede karakter "
      "n-gram özniteliklerinin ve Türkçe'ye özgü bir dil modelinin seçilmesinin temel gerekçesidir.")

    # ---- 2 Veri
    H1("2. Kullanılan Veri")
    P("Projede HuggingFace üzerinde herkese açık olarak yayımlanan **winvoker/turkish-sentiment-analysis-dataset** "
      "(CC BY-SA 4.0 lisansı) veri seti kullanıldı. Veri seti birden fazla kaynağın birleştirilmesiyle oluşturulmuştur: "
      "e-ticaret ürün yorumları, HUMIR film yorumları, mağaza yorumları, tweetler ve Vikipedi cümleleri.")
    grid(["", "Ham", "Temizlenmiş", "Çıkarılan"],
         [["Eğitim", num(eda["ham_egitim"]), num(eda["temiz_egitim"]), num(eda["cikarilan_tekrar_veya_bos_egitim"])],
          ["Test", num(eda["ham_test"]), num(eda["temiz_test"]), num(eda["cikarilan_sizinti_veya_tekrar_test"])]],
         [3, 3.5, 3.5, 3.5])
    P("**Veri ön işleme.** Metinler Türkçe'ye uygun biçimde küçük harfe çevrildi. Python'un standart `lower()` "
      "fonksiyonu \"I\" harfini \"i\" yaptığı için Türkçe'de hatalıdır; bu yüzden I→ı ve İ→i dönüşümü elle yapıldı. "
      "URL'ler ve kullanıcı adları özel simgelerle değiştirildi, fazla boşluklar temizlendi. Tekrarlanan ve boş metinler "
      "çıkarıldı. Ayrıca **veri sızıntısını** önlemek için, test setinde olup eğitim setinde de birebir bulunan "
      f"metinler test setinden atıldı (toplam {eda['cikarilan_sizinti_veya_tekrar_test']} örnek).")
    figure("01_sinif_dagilimi.png", "Şekil 1. Eğitim setinde sınıf dağılımı", 11)
    P(f"Sınıflar dengesizdir: olumlu örnekler ({num(eda['egitim_etiket']['Olumlu'])}), olumsuz örneklerin "
      f"({num(eda['egitim_etiket']['Olumsuz'])}) yaklaşık 4,6 katıdır. Bu nedenle değerlendirmede yalnızca doğruluk değil, "
      "sınıfları eşit ağırlıklandıran **makro F1** skoru da temel ölçüt olarak kullanıldı.")
    figure("02_kaynak_etiket.png", "Şekil 2. Veri kaynağına göre etiket dağılımı: nötr sınıfı neredeyse tamamen Vikipedi'den geliyor", 13)
    P("Keşifsel analizin en önemli bulgusu Şekil 2'de görülüyor: **nötr etiketli örneklerin %99,7'si Vikipedi'den** "
      "geliyor ve hiçbir yorum kaynağında nötr örnek yok. Bu durum, modelin \"nötr\" kavramını duygusuzluk olarak değil, "
      "**ansiklopedik yazım dili** olarak öğrenme riskini doğurur (bkz. Bölüm 6).")
    figure("03_uzunluk.png", "Şekil 3. Metin uzunluğu dağılımı (medyan 12 kelime)", 12)

    # ---- 3 Araçlar
    H1("3. Kullanılan Araçlar")
    grid(["Araç", "Kullanım amacı"], [
        ["Python 3.14", "Ana programlama dili"],
        ["pandas, pyarrow", "Veri okuma (Parquet), temizleme ve analiz"],
        ["scikit-learn", "TF-IDF, Naive Bayes, Lojistik Regresyon, Doğrusal SVM, metrikler"],
        ["PyTorch, HuggingFace Transformers", "DistilBERTurk modelinin ince ayarı ve çıkarımı"],
        ["matplotlib, seaborn", "Grafikler ve karışıklık matrisleri"],
        ["Streamlit", "Etkileşimli web demo uygulaması"],
        ["Git, GitHub", "Sürüm kontrolü ve proje paylaşımı"],
        ["python-docx, python-pptx", "Rapor ve sunumun kodla, sonuç dosyalarından otomatik üretilmesi"],
    ], [5, 11])
    P("Tüm deneyler ekran kartı (GPU) olmayan, 8 çekirdekli ve 7,7 GB RAM'li bir dizüstü bilgisayarda çalıştırıldı. "
      "Bu donanım kısıtı, derin öğrenme modelinin seçiminde belirleyici oldu (bkz. Bölüm 6).")

    # ---- 4 Yöntem
    H1("4. Uygulanan Yöntem")
    H2("4.1. Klasik makine öğrenmesi")
    P("Metinler sayısal vektörlere **TF-IDF** (terim frekansı × ters belge frekansı) yöntemiyle dönüştürüldü. "
      "İki tür öznitelik birleştirildi:")
    bullets([
        "**Kelime n-gramları (1–2):** \"tavsiye ederim\", \"hiç beğenmedim\" gibi kelime ve kelime ikilileri "
        "(en fazla 200.000 öznitelik),",
        "**Karakter n-gramları (3–5):** \"beğenmedim\", \"beğenmedik\" ve \"beğenmeyen\" gibi biçimlerdeki ortak "
        "\"beğenme\" parçasını yakalar. Türkçe'nin eklemeli yapısı ve yazım hataları için kritik önemdedir "
        "(en fazla 200.000 öznitelik).",
    ])
    P("Bu öznitelikler üzerinde üç model eğitildi: **Complement Naive Bayes** (hızlı temel model), "
      "**Lojistik Regresyon** (olasılık verir ve kararları açıklanabilir) ve **Doğrusal SVM**. Sınıf dengesizliğine "
      "karşı LR ve SVM'de `class_weight=\"balanced\"` kullanıldı. Klasik modeller temizlenmiş eğitim setinin tamamıyla "
      "eğitildi.")
    H2("4.2. Derin öğrenme: DistilBERTurk ince ayarı")
    P("Derin öğrenme modeli olarak, Türkçe metinlerle önceden eğitilmiş **dbmdz/distilbert-base-turkish-cased** "
      "(DistilBERTurk) kullanıldı. BERT tabanlı modeller kelimeleri bağlamlarıyla birlikte temsil eder; örneğin "
      "\"fena\" kelimesini \"hiç fena değil\" ifadesi içinde farklı yorumlayabilir. Modelin üzerine 3 sınıflı bir "
      "sınıflandırma katmanı eklendi ve tüm ağırlıklar birlikte güncellendi (ince ayar).")
    if B:
        grid(["Hiperparametre", "Değer"], [
            ["Eğitim örneği", f"{num(B['egitim_ornegi'])} (her sınıftan eşit sayıda, dengeli)"],
            ["Epoch", str(B["epoch"])], ["En fazla token", str(B["max_len"])],
            ["Batch boyutu / öğrenme oranı", "16 / 5e-5 (AdamW, doğrusal ısınma + azalma)"],
            ["Eğitim süresi (CPU)", f"{B['egitim_suresi_sn']/60:.0f} dakika".replace(".", ",")],
        ], [6, 10])
    figure("08_bert_kayip.png", "Şekil 4. DistilBERTurk eğitim kaybı", 12)
    H2("4.3. Değerlendirme tasarımı")
    bullets([
        "**Adil karşılaştırma:** Tüm modeller, test setinden sınıf oranları korunarak (katmanlı) seçilen aynı "
        "**6.000 örneklik alt küme** üzerinde ölçüldü. Klasik modeller ayrıca tam test setinde de değerlendirildi.",
        "**Metrikler:** doğruluk, makro F1, sınıf bazında F1, karışıklık matrisi, eğitim ve tahmin süresi.",
        "**Kaynaklar arası genelleme:** Yalnızca ürün yorumlarıyla eğitilen bir model; film yorumları, tweetler ve "
        "mağaza yorumları üzerinde (olumlu/olumsuz) test edildi.",
        "**Zorlu test seti:** Veri setinde bulunmayan 34 cümle elle yazıldı. Bu cümleler 5 kategoriye ayrıldı: nötr yorum, "
        "olumsuzlama, ironi, günlük dil (yazım hatası, emoji) ve karışık duygu. Amaç, modelin gerçek dünyadaki zor "
        "durumlarda nasıl davrandığını görmekti.",
    ])

    # ---- 5 Sonuçlar
    H1("5. Elde Edilen Sonuçlar")
    H2("5.1. Model karşılaştırması")
    rows = [[r["Model"], f3(r["Doğruluk"]), f3(r["Makro F1"]), f3(r["Olumsuz F1"]), f3(r["Nötr F1"]),
             f3(r["Olumlu F1"]), f"{r['Eğitim süresi (sn)']:.0f}", f"{r['Tahmin (ms/örnek)']:.3f}".replace(".", ",")]
            for _, r in table.iterrows()]
    grid(["Model", "Doğr.", "Makro F1", "Olumsuz F1", "Nötr F1", "Olumlu F1", "Eğitim (sn)", "ms/örnek"],
         rows, [4.6, 1.5, 1.6, 1.7, 1.5, 1.6, 1.7, 1.6])
    figure("04_model_karsilastirma.png", "Şekil 5. Aynı 6.000 örneklik test kümesinde model karşılaştırması", 15)
    P(f"Klasik modeller arasında, kelime ve karakter n-gramlarını birlikte kullanan Doğrusal SVM ve Lojistik "
      f"Regresyon, yalnızca kelime kullanan Naive Bayes'i açık farkla geçti (makro F1 {f3(svm_f1)} ve {f3(lr_f1)}, "
      f"NB: {f3(sub(NB)['macro_f1'])}). Bu fark özellikle **olumsuz** sınıfta belirgin. Karakter n-gramları, Türkçe'nin "
      "eklemeli yapısından kaynaklanan biçim çeşitliliğini yakalayabildiği için katkı sağlıyor.")
    if B:
        diff = bert_f1 - max(svm_f1, lr_f1)
        if diff > 0.005:
            s = (f"DistilBERTurk, tam veri setinin yalnızca %{B['egitim_ornegi']/eda['temiz_egitim']*100:.1f}'i ile "
                 f"eğitilmesine rağmen en yüksek makro F1 skoruna ({f3(bert_f1)}) ulaştı. Önceden eğitimle edinilmiş dil "
                 "bilgisi, az veriyle yüksek başarım sağlıyor.")
        elif diff > -0.01:
            s = (f"DistilBERTurk, eğitim verisinin yalnızca %{B['egitim_ornegi']/eda['temiz_egitim']*100:.1f}'i "
                 f"({num(B['egitim_ornegi'])} örnek) ile eğitilmesine rağmen klasik modellerle **neredeyse aynı** "
                 f"başarıma ulaştı (makro F1 {f3(bert_f1)}). Bu sonuç, önceden eğitilmiş dil modellerinin veri "
                 "verimliliğini gösteriyor.")
        else:
            s = (f"DistilBERTurk, eğitim verisinin yalnızca %{B['egitim_ornegi']/eda['temiz_egitim']*100:.1f}'i "
                 f"({num(B['egitim_ornegi'])} örnek) ile eğitildiği için tam veriyle eğitilen klasik modellerin "
                 f"gerisinde kaldı (makro F1 {f3(bert_f1)}). Bu, adil bir mimari karşılaştırması değil, **CPU kısıtı "
                 "altındaki** bir karşılaştırmadır. Model yaklaşık "
                 f"{eda['temiz_egitim']/B['egitim_ornegi']:.0f} kat daha az veri gördü. Ayrıca dengeli (her sınıftan eşit) "
                 "örneklemle eğitildiği için gerçek test dağılımında olumsuz sınıfı olduğundan sık tahmin ediyor: olumsuz "
                 f"sınıfta duyarlılık (recall) {f3(sub(BN)['per_class']['Negative']['recall'])}, kesinlik (precision) ise "
                 f"yalnızca {f3(sub(BN)['per_class']['Negative']['precision'])}. Bu durum *öncül olasılık kayması* (prior "
                 "shift) olarak bilinir. Eğitim süresi, bilgisayarın eğitim sırasında yaklaşık 35 dakika uyku/bekleme "
                 "durumunda kalmasını da içerir.")
        P(s + f" Buna karşılık DistilBERTurk örnek başına yaklaşık {B['tahmin_ms_ornek']:.1f} ms'de tahmin yapıyor. "
              f"Lojistik Regresyon ise yaklaşık {cl[LR]['tahmin_ms_ornek']:.2f} ms'de tahmin yapıyor; aradaki fark "
              f"yaklaşık {B['tahmin_ms_ornek']/max(cl[LR]['tahmin_ms_ornek'],1e-6):.0f} kat.")
    figure("05_cm_lr.png", "Şekil 6. Lojistik Regresyon karışıklık matrisi (tam test seti, satır normalize)", 9)
    figure("06_cm_bert.png", "Şekil 7. DistilBERTurk karışıklık matrisi (6.000 örneklik alt küme)", 9)
    P("Karışıklık matrisleri, hataların neredeyse tamamının **olumlu ↔ olumsuz** arasında olduğunu gösteriyor. "
      "Nötr sınıfı ise neredeyse kusursuz ayrılıyor. Bu \"kusursuzluğun\" nedeni Bölüm 6'da tartışılıyor.")

    H2("5.2. Kaynak bazında başarım ve kaynaklar arası genelleme")
    kb = cl[LR]["kaynak_bazli"]
    grid(["Kaynak", "Test örneği", "LR doğruluk (3 sınıf, tüm kaynaklarla eğitim)", "Yalnız ürün yorumuyla eğitim — makro F1 (ikili)"],
         [[k, num(kb[k]["n"]), pct(kb[k]["accuracy"]), f3(cross[k]["macro_f1"]) if k in cross else "—"]
          for k in ["urun_yorumlari", "HUMIR", "magaza_yorumlari", "tweet-pn", "wiki"]], [3.5, 2.5, 5, 5])
    figure("07_kaynaklar_arasi.png", "Şekil 8. Yalnızca ürün yorumlarıyla eğitilen modelin diğer kaynaklardaki başarımı", 12)
    P(f"Genel doğruluk %{cl[LR]['tam_test']['accuracy']*100:.1f} olsa da bu ortalama, kaynaklar arasındaki büyük "
      f"farkları gizliyor: Vikipedi cümlelerinde %{kb['wiki']['accuracy']*100:.1f}, tweetlerde ise yalnızca "
      f"%{kb['tweet-pn']['accuracy']*100:.1f} doğruluk elde edildi. Yalnızca ürün yorumlarıyla eğitilen model tweetlerde "
      f"makro F1 {f3(cross['tweet-pn']['macro_f1'])} skoruna düştü. Bu, ikili bir problem için rastgele tahmine yakın "
      "bir değer. Film yorumlarında (HUMIR) ise skor "
      f"{f3(cross['HUMIR']['macro_f1'])} oldu. Bu sonuç, bir alanda eğitilen modelin başka bir alana **olduğu gibi "
      "aktarılamayacağını** açıkça gösteriyor (alan kayması, *domain shift*).")

    H2("5.3. Zorlu test seti")
    cats = [("nötr-yorum", "Nötr yorum (\"Kargo salı günü geldi.\")"), ("olumsuzlama", "Olumsuzlama (\"Hiç fena değil\")"),
            ("ironi", "İroni (\"Harika! Üç günde bozuldu.\")"), ("gunluk-dil", "Günlük dil, emoji, yazım hatası"),
            ("karisik", "Karışık duygu (\"…ama…\")"), ("TOPLAM", "TOPLAM (34 cümle)")]
    models_in = list(chal.Model.unique())
    grid(["Kategori"] + models_in,
         [[lab] + [pct(ch(m, c)) for m in models_in] for c, lab in cats], [7] + [4.5] * len(models_in))
    figure("09_zorlu_set.png", "Şekil 9. Elle yazılmış zorlu test setinde kategori bazında doğruluk", 14)
    P(f"Test setinde %{cl[LR]['tam_test']['accuracy']*100:.0f} civarında doğruluk gösteren modeller, elle yazılmış "
      f"zorlu cümlelerde yalnızca {pct(ch(LRN,'TOPLAM'))} doğruluğa ulaşabildi (iki model de aynı oranda). Ancak "
      "**hata türleri tamamen farklı**:")
    bullets([
        f"**Nötr ürün yorumları:** LR bu cümlelerin hiçbirini doğru bilemedi ({pct(ch(LRN,'nötr-yorum'))}). \"Paket iki "
        "parça halinde geldi.\" gibi duygusuz cümlelerin neredeyse tamamına \"olumlu\" dedi. Bu, kısayol öğrenmenin "
        "doğrudan kanıtı: LR için nötr, \"Vikipedi gibi yazılmış metin\" anlamına geliyor. DistilBERTurk ise "
        f"{pct(ch(BNN,'nötr-yorum'))} doğrulukla kısayola çok daha az bağımlı. Bağlamsal temsiller, cümlenin "
        "duygusal içerik taşımadığını kısmen yakalayabiliyor.",
        f"**Olumsuzlama:** LR {pct(ch(LRN,'olumsuzlama'))}, DistilBERTurk {pct(ch(BNN,'olumsuzlama'))}. "
        "Beklenenin aksine BERT \"hiç fena değil\", \"şikayetim yok\" gibi ifadeleri olumsuz sınıfladı. Bunun "
        "nedeni büyük olasılıkla az veri (4.500 örnek) ve olumsuz sınıfa kayan dengeli eğitimdir. LR'nin kelime ikilileri "
        "(\"şikayetim yok\", \"fena değil\") bu kalıpları ezberleyebiliyor.",
        f"**İroni:** en zor kategori (LR {pct(ch(LRN,'ironi'))}, DistilBERTurk {pct(ch(BNN,'ironi'))}). \"Mükemmel\", "
        "\"süper\", \"ne güzel\" gibi olumlu kelimeler cümlenin alaycı anlamını bastırıyor.",
        "**Günlük dil ve emoji:** iki model de iyi (%83). Karakter n-gramları ve alt-kelime (WordPiece) "
        "tokenizasyonu yazım hatalarına (\"cok guzel urun\") karşı dayanıklı.",
    ])
    H2("5.4. Açıklanabilirlik: model neye bakıyor?")
    figure("10_belirleyici_kelimeler.png", "Şekil 10. Lojistik regresyonda sınıf başına en belirleyici kelimeler", 16)
    P("Lojistik regresyon, her kelimeye sınıf başına bir ağırlık verdiği için kararları doğrudan yorumlanabilir. "
      f"Olumlu sınıfta \"{', '.join(words['Positive'][:4])}\", olumsuz sınıfta \"{', '.join(words['Negative'][:4])}\" "
      f"gibi beklenen ifadeler öne çıktı. Nötr sınıfında ise \"{', '.join(words['Notr'][:4])}\" gibi ansiklopedik metin "
      "özellikleri belirleyici oldu. Bu durum kısayol öğrenme hipotezini doğrudan destekliyor. Uygulamada her tahmin "
      "için kararı en çok etkileyen ifadeler kullanıcıya gösteriliyor.")
    H2("5.5. Uygulama")
    P("Eğitilen modeller bir **Streamlit** web uygulamasıyla sunuldu (`streamlit run app/app.py`). Uygulamanın dört sekmesi var:")
    bullets([
        "**Tek metin:** Kullanıcının yazdığı metin için iki modelin olasılıkları yan yana gösterilir. Model emin "
        "değilse (olasılık < 0,6) uyarı verilir. LR kararını en çok etkileyen ifadeler listelenir.",
        "**Toplu analiz:** `text` sütunlu bir CSV dosyası yüklenir, her satır sınıflandırılır, dağılım grafiği "
        "çizilir ve sonuçlar indirilebilir.",
        "**Model başarımı:** Karşılaştırma tablosu ve grafikler.",
        "**Sınırlılıklar:** Kullanıcıyı modelin zayıf yönleri konusunda bilgilendiren bölüm.",
    ])
    app_shot = DOCS / "uygulama_ekran.png"
    if app_shot.exists():
        doc.add_picture(str(app_shot), width=Cm(15))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph("Şekil 11. Streamlit uygulaması: iki modelin tahmini ve LR kararını etkileyen ifadeler")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic = True; c.runs[0].font.size = Pt(9.5)

    # ---- 6 Sorunlar
    H1("6. Karşılaşılan Sorunlar ve Çözümler")
    grid(["Sorun", "Etkisi", "Çözüm / Ders"], [
        ["Nötr sınıfının neredeyse tamamı Vikipedi'den geliyor (kısayol öğrenme)",
         "Nötr F1 ≈ 0,99 yanıltıcı derecede yüksek; nötr ürün yorumları yanlış sınıflandırılıyor",
         "Kaynak bazlı analiz ve zorlu test seti ile ortaya çıkarıldı. Raporda ve uygulamada açıkça belirtildi."],
        ["GPU yok; BERTurk (110M parametre) CPU'da adım başına ~11 sn",
         "Tam model ince ayarı saatler sürecekti",
         "Damıtılmış DistilBERTurk'e geçildi (~4 sn/adım), dengeli 4.500 örneklik alt küme kullanıldı"],
        ["7,7 GB RAM; 440 bin metin × 400 bin öznitelik",
         "Bellek baskısı, eğitimin yavaşlaması",
         "Seyrek (sparse) matrisler kullanıldı, eğitimler sırayla çalıştırıldı, gereksiz veri bellekten silindi"],
        ["Python lower() Türkçe'de hatalı (I→i)",
         "\"ISLAK\" → \"islak\" gibi yanlış kelimeler oluşur",
         "Türkçe'ye özgü küçük harf dönüşümü yazıldı"],
        ["Train/test arasında birebir aynı metinler",
         "Test skorunu yapay olarak yükseltir (veri sızıntısı)",
         f"Eğitimde bulunan {eda['cikarilan_sizinti_veya_tekrar_test']} metin test setinden çıkarıldı"],
        ["Sınıf dengesizliği (olumlu ≈ 4,6 × olumsuz)",
         "Olumsuz sınıfın başarımı düşüyor",
         "class_weight=balanced, BERT için dengeli örnekleme, makro F1 ölçütü"],
        ["pandas 3 sürümünde groupby.apply davranışı değişti",
         "Katmanlı örnekleme kodu hata verdi",
         "groupby().sample() kullanılarak yeniden yazıldı"],
    ], [4.5, 5, 6.5])

    # ---- 7 Etik
    H1("7. Etik Yönler")
    bullets([
        "**Veri ve gizlilik:** Kullanılan veri seti herkese açık ve lisanslıdır (CC BY-SA 4.0). Ancak tweetler ve "
        "yorumlar gerçek kişiler tarafından yazılmıştır ve kişi bilgisi içerebilir. Projede URL'ler ve kullanıcı adları "
        "maskelendi. Ham veri depoya yüklenmedi, yalnızca indirme bağlantısı verildi.",
        "**Yanlılık (bias):** Veri ağırlıklı olarak e-ticaret yorumlarından ve standart Türkçe'den oluşuyor. Yöresel "
        "ağızlar, Kürtçe/Arapça kelimelerle karışık Türkçe veya genç kuşak argosu yeterince temsil edilmiyor. Model bu "
        "grupların metinlerinde daha kötü çalışabilir ve bu durum belirli grupların görüşlerinin sistematik olarak yanlış "
        "okunmasına yol açabilir.",
        "**Yanlış kullanım riski:** Duygu analizi; çalışanların yazışmalarını izlemek, muhalif görüşleri tespit etmek "
        "ya da bireyler hakkında otomatik kararlar (işe alım, kredi, moderasyon) vermek için kötüye kullanılabilir. "
        "Bu sistem yalnızca **toplu eğilimleri izlemek** için bir karar destek aracı olarak tasarlandı. Bireyler hakkında "
        "tek başına karar vermek için kullanılmamalıdır.",
        "**Şeffaflık:** Uygulama her tahminle birlikte bir güven skoru ve kararı etkileyen ifadeleri gösteriyor. Model "
        "emin değilse kullanıcıyı uyarıyor. Sınırlılıklar uygulamanın içinde ayrı bir sekmede açıklanıyor.",
        "**Yanıltıcı başarı iddiası:** %96 doğruluk etkileyici görünse de bu sayı kısmen veri setindeki bir kısayoldan "
        "kaynaklanıyor. Sonuçları bu bağlamı vermeden sunmak, sistemin olduğundan daha güvenilir sanılmasına yol açar. "
        "Bu yüzden zorlu test seti ve kaynak bazlı sonuçlar raporda açıkça paylaşıldı.",
        "**Çevresel maliyet:** Derin öğrenme modeli klasik modele göre çok daha fazla işlem gücü ve enerji gerektiriyor. "
        "Benzer doğruluk sağlandığında daha hafif modelin tercih edilmesi hem ekonomik hem çevresel açıdan daha "
        "sorumlu bir yaklaşım.",
    ])

    # ---- 8 Sınırlılıklar
    H1("8. Sınırlılıklar ve Gelecek Çalışmalar")
    bullets([
        "Nötr sınıfı gerçek \"duygusuz yorumları\" temsil etmiyor. Gerçek kullanım için nötr ürün yorumlarının "
        "etiketlenmesi gerekiyor.",
        "DistilBERTurk, CPU kısıtı nedeniyle verinin küçük bir bölümüyle ve 2 epoch eğitildi. GPU ile tam BERTurk'ün "
        "tüm veriyle eğitilmesi daha adil bir karşılaştırma sağlar.",
        "Zorlu test seti 34 cümleyle küçük ve tek kişi tarafından yazıldı. Sonuçlar eğilim gösterir ama istatistiksel "
        "olarak kesin değildir.",
        "İroni, alaycılık ve karışık duygu (\"ekranı güzel ama bataryası berbat\") için cümle düzeyi yetersiz kalıyor. "
        "**Görüş tabanlı (aspect-based) duygu analizi** ile ürünün her özelliği ayrı değerlendirilebilir.",
        "Model zamanla güncelliğini yitirebilir (yeni argo, yeni ürünler). Düzenli yeniden eğitim ve izleme gerekiyor.",
        "Gelecekte büyük dil modelleriyle (LLM) sıfır-örnekli (zero-shot) sınıflandırma ile karşılaştırma yapılabilir.",
    ])

    # ---- 9 Sonuç
    H1("9. Sonuç")
    P("Bu projede Türkçe duygu analizi için klasik makine öğrenmesi ve derin öğrenme yöntemleri aynı koşullarda "
      "karşılaştırıldı ve çalışan bir uygulama geliştirildi. Doğru öznitelik mühendisliğiyle (kelime + karakter "
      "n-gram) basit doğrusal modeller güçlü, hızlı ve açıklanabilir sonuçlar verdi. Önceden eğitilmiş Türkçe dil modeli "
      "ise verinin yalnızca %1'iyle daha düşük genel skora ulaştı, ancak nötr ürün yorumlarında kısayola çok daha az "
      "bağımlı olduğunu gösterdi; yani iki yaklaşımın güçlü yanları birbirini tamamlıyor. Projenin en önemli çıktısı, **yüksek bir test skorunun tek "
      "başına güvenilirlik anlamına gelmediğinin** gösterilmesi oldu. Veri setinin nasıl oluşturulduğu incelenmeden, "
      "farklı kaynaklarda ve zor örneklerde sınanmadan bir yapay zeka modeline güvenilmemelidir.")

    # ---- 10 GitHub
    H1("10. GitHub Deposu")
    P(f"Projenin tüm kodları, sonuç dosyaları, grafikleri, bu rapor ve sunum dosyası şu adreste yer alıyor: **{REPO}**")
    shot = DOCS / "github_ekran_goruntusu.png"
    if shot.exists():
        doc.add_picture(str(shot), width=Cm(16))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph("Şekil 12. Projenin GitHub deposu"); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True; c.runs[0].font.size = Pt(9.5)
    else:
        P("[GitHub deposunun ekran görüntüsü buraya eklenecek.]").runs[0].italic = True

    # ---- Kaynakça
    H1("Kaynakça")
    for ref in [
        "winvoker. Turkish Sentiment Analysis Dataset. HuggingFace, https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset",
        "Schweter, S. (2020). BERTurk — BERT models for Turkish. Zenodo. https://huggingface.co/dbmdz",
        "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.",
        "Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.",
        "Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence, 2, 665–673.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.",
        "Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP (Demos).",
    ]:
        doc.add_paragraph(ref, style="List Number")

    # Sayfa numarası
    footer = sec.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
        run._r.append(e)
    out = DOCS / "Proje_Raporu.docx"
    doc.save(out)
    print("Rapor:", out)


def rich(p, text):
    """**kalın** ve *italik* işaretlerini Word biçimlendirmesine çevirir."""
    import re
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(10)
        elif part.startswith("*"):
            p.add_run(part[1:-1]).italic = True
        else:
            p.add_run(part)
    return p


def para(doc, text, **kw):
    p = doc.add_paragraph()
    rich(p, text)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


# ============================================================== SUNUM (PPTX)
NAVY, TEAL, CORAL, GREY, LIGHT = (PRGB(0x1D, 0x3D, 0x5C), PRGB(0x2A, 0x9D, 0x8F), PRGB(0xE7, 0x6F, 0x51),
                                  PRGB(0x55, 0x5B, 0x66), PRGB(0xF4, 0xF6, 0xF8))


def build_slides():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    W, Hh = prs.slide_width, prs.slide_height

    def box(s, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE):
        sh = s.shapes.add_shape(shape, x, y, w, h)
        sh.fill.solid(); sh.fill.fore_color.rgb = color; sh.line.fill.background()
        return sh

    def text(s, x, y, w, h, t, size=18, color=GREY, bold=False, align=PP_ALIGN.LEFT):
        tb = s.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
        lines = t if isinstance(t, list) else [t]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align; p.space_after = PPt(8)
            r = p.add_run(); r.text = line
            r.font.size = PPt(size); r.font.color.rgb = color; r.font.bold = bold; r.font.name = "Calibri"
        return tb

    def slide(title, kicker=None, notes=None):
        s = prs.slides.add_slide(blank)
        box(s, 0, 0, W, Inches(0.12), TEAL)
        if kicker:
            text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.4), kicker.upper(), 12, TEAL, True)
        text(s, Inches(0.6), Inches(0.65), Inches(12), Inches(0.9), title, 30, NAVY, True)
        text(s, Inches(11.6), Inches(7.0), Inches(1.5), Inches(0.4), str(len(prs.slides)), 11, GREY, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def bullets(s, items, x=Inches(0.7), y=Inches(1.75), w=Inches(12), size=20):
        tb = s.shapes.add_textbox(x, y, w, Inches(5)); tf = tb.text_frame; tf.word_wrap = True
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = PPt(14)
            r0 = p.add_run(); r0.text = "▪  "; r0.font.color.rgb = TEAL; r0.font.size = PPt(size)
            head, _, rest = it.partition("|")
            r = p.add_run(); r.text = head; r.font.size = PPt(size); r.font.bold = bool(rest); r.font.color.rgb = NAVY
            if rest:
                r2 = p.add_run(); r2.text = " " + rest; r2.font.size = PPt(size); r2.font.color.rgb = GREY

    def img(s, name, x, y, w=None, h=None):
        if (FIG / name).exists():
            s.shapes.add_picture(str(FIG / name), x, y, width=w, height=h)

    def stat(s, x, y, big, small, color=TEAL):
        box(s, x, y, Inches(2.9), Inches(1.7), LIGHT)
        text(s, x, y + Inches(0.15), Inches(2.9), Inches(0.9), big, 40, color, True, PP_ALIGN.CENTER)
        text(s, x + Inches(0.1), y + Inches(1.0), Inches(2.7), Inches(0.7), small, 13, GREY, align=PP_ALIGN.CENTER)

    # 1 Kapak
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, Hh, NAVY)
    box(s, Inches(0.8), Inches(2.3), Inches(0.12), Inches(2.4), TEAL)
    text(s, Inches(1.2), Inches(2.1), Inches(11), Inches(1), "Türkçe Duygu Analizi", 50, PRGB(255, 255, 255), True)
    text(s, Inches(1.2), Inches(3.2), Inches(11), Inches(1.2),
         "Klasik makine öğrenmesi ile derin öğrenmenin karşılaştırılması\nve yüksek skorların eleştirel değerlendirmesi",
         22, PRGB(0xC9, 0xD6, 0xE3))
    text(s, Inches(1.2), Inches(5.6), Inches(11), Inches(1), [f"{AUTHOR} · {COURSE}", REPO], 15, PRGB(0xC9, 0xD6, 0xE3))

    # 2 Problem
    s = slide("Neden Türkçe duygu analizi?", "Amaç",
              "Binlerce yorumu elle okumak imkânsız; otomatik sınıflandırma gerekir. Türkçe'nin eklemeli yapısı ek zorluk yaratır.")
    bullets(s, ["Problem:|Ürün yorumları, tweetler ve film eleştirileri elle okunamayacak kadar çok.",
                "Görev:|Bir metni Olumlu / Olumsuz / Nötr olarak otomatik sınıflandırmak.",
                "Türkçe'nin zorluğu:|Eklemeli dil — \"beğen-me-di-m\". Olumsuzluk kelimenin içinde.",
                "Araştırma sorusu 1:|Klasik ML mi, derin öğrenme mi? Doğruluk, hız ve maliyet karşılaştırması.",
                "Araştırma sorusu 2:|Yüksek test skoru gerçek dünyadaki başarımı gösteriyor mu?"])

    # 3 Veri
    s = slide("Veri seti: ~440.000 Türkçe metin", "Veri")
    img(s, "02_kaynak_etiket.png", Inches(6.4), Inches(1.6), w=Inches(6.6))
    bullets(s, [f"Eğitim:|{num(eda['temiz_egitim'])} metin", f"Test:|{num(eda['temiz_test'])} metin",
                "Kaynaklar:|ürün yorumu, film (HUMIR), tweet, mağaza, Vikipedi",
                "Temizlik:|Türkçe küçük harf (I→ı), URL/kullanıcı maskeleme, tekrar ve sızıntı temizliği",
                "Dengesizlik:|olumlu ≈ 4,6 × olumsuz → makro F1"], w=Inches(5.7), size=17)

    # 4 Kritik bulgu
    s = slide("Kritik bulgu: \"Nötr\" = Vikipedi", "Keşifsel analiz",
              "Nötr sınıfının %99,7'si Vikipedi'den. Model nötrü duygusuzluk olarak değil, ansiklopedik dil olarak öğrenebilir.")
    stat(s, Inches(0.8), Inches(2.0), "%99,7", "nötr örneklerin Vikipedi'den gelme oranı", CORAL)
    stat(s, Inches(0.8), Inches(4.0), "0", "yorum kaynaklarındaki nötr örnek sayısı", CORAL)
    bullets(s, ["Risk:|Model \"nötr\"ü duygusuzluk değil, ansiklopedik yazım dili olarak öğrenebilir.",
                "Sonuç:|Nötr sınıfında yanıltıcı derecede yüksek başarı.",
                "Test edildi:|kaynak bazlı analiz + elle yazılmış zorlu test seti (8. ve 9. slaytlar)."],
            x=Inches(4.2), y=Inches(2.0), w=Inches(8.5), size=19)

    # 5 Yöntem
    s = slide("Yöntem", "İki yaklaşım")
    box(s, Inches(0.6), Inches(1.7), Inches(5.9), Inches(4.9), LIGHT)
    box(s, Inches(6.9), Inches(1.7), Inches(5.9), Inches(4.9), LIGHT)
    text(s, Inches(0.9), Inches(1.85), Inches(5.4), Inches(0.6), "Klasik makine öğrenmesi", 22, TEAL, True)
    text(s, Inches(0.9), Inches(2.6), Inches(5.4), Inches(3.8),
         ["TF-IDF kelime n-gram (1–2)", "TF-IDF karakter n-gram (3–5) → Türkçe ekler",
          "Naive Bayes · Lojistik Regresyon · Doğrusal SVM", f"Tüm eğitim verisi ({num(eda['temiz_egitim'])})",
          "Dengeli sınıf ağırlığı"], 17)
    text(s, Inches(7.2), Inches(1.85), Inches(5.4), Inches(0.6), "Derin öğrenme", 22, CORAL, True)
    text(s, Inches(7.2), Inches(2.6), Inches(5.4), Inches(3.8),
         ["DistilBERTurk (Türkçe önceden eğitilmiş)", "İnce ayar (fine-tuning), PyTorch",
          f"{num(B.get('egitim_ornegi', 0))} dengeli örnek, {B.get('epoch', 2)} epoch", "CPU kısıtı (GPU yok)",
          "Bağlamı anlar: \"hiç fena değil\""], 17)

    # 6 Sonuçlar
    s = slide("Sonuçlar: model karşılaştırması", "Sonuçlar")
    img(s, "04_model_karsilastirma.png", Inches(0.5), Inches(1.6), w=Inches(7.6))
    stat(s, Inches(8.6), Inches(1.7), f3(svm_f1), "Doğrusal SVM makro F1", TEAL)
    if B:
        stat(s, Inches(8.6), Inches(3.6), f3(bert_f1), f"DistilBERTurk makro F1\n({num(B['egitim_ornegi'])} örnekle)", CORAL)
    text(s, Inches(8.4), Inches(5.5), Inches(4.6), Inches(1.5),
         f"Tahmin hızı: LR ≈ {cl[LR]['tahmin_ms_ornek']:.2f} ms · BERT ≈ {B.get('tahmin_ms_ornek', 0):.1f} ms / örnek", 14)

    # 7 Karışıklık
    s = slide("Hatalar nerede?", "Hata analizi")
    img(s, "05_cm_lr.png", Inches(0.8), Inches(1.6), h=Inches(4.9))
    img(s, "06_cm_bert.png", Inches(6.9), Inches(1.6), h=Inches(4.9))
    text(s, Inches(0.8), Inches(6.6), Inches(12), Inches(0.6),
         "Hataların çoğu olumlu ↔ olumsuz arasında; nötr neredeyse kusursuz ayrılıyor… çünkü Vikipedi.", 16, NAVY, True)

    # 8 Kaynaklar arası
    s = slide("Başka bir alana genelleşiyor mu?", "Alan kayması")
    img(s, "07_kaynaklar_arasi.png", Inches(0.5), Inches(1.6), w=Inches(7.2))
    bullets(s, ["Deney:|yalnızca ürün yorumlarıyla eğit → diğer kaynaklarda test et",
                f"Tweet:|makro F1 {f3(cross['tweet-pn']['macro_f1'])} (rastgeleye yakın)",
                f"Film:|makro F1 {f3(cross['HUMIR']['macro_f1'])}",
                "Ders:|bir alanda eğitilen model başka bir alana olduğu gibi aktarılamaz."],
            x=Inches(8.0), y=Inches(1.8), w=Inches(5), size=17)

    # 9 Zorlu set
    s = slide("Zorlu test seti: 34 elle yazılmış cümle", "Gerçek dünya testi")
    img(s, "09_zorlu_set.png", Inches(0.4), Inches(1.6), w=Inches(7.9))
    bullets(s, [f"Toplam:|iki model de {pct(ch(LRN, 'TOPLAM'))} (test setinde ~%96!)",
                f"Nötr yorum:|LR {pct(ch(LRN, 'nötr-yorum'))} — \"Paket iki parça halinde geldi.\" → olumlu",
                f"…ama BERT:|{pct(ch(BNN, 'nötr-yorum'))} → kısayola daha az bağımlı",
                f"Olumsuzlama:|LR {pct(ch(LRN, 'olumsuzlama'))} · BERT {pct(ch(BNN, 'olumsuzlama'))}",
                f"İroni:|LR {pct(ch(LRN, 'ironi'))} · BERT {pct(ch(BNN, 'ironi'))}"],
            x=Inches(8.5), y=Inches(1.8), w=Inches(4.6), size=15)

    # 10 Açıklanabilirlik
    s = slide("Model neye bakıyor?", "Açıklanabilirlik")
    img(s, "10_belirleyici_kelimeler.png", Inches(0.5), Inches(1.6), w=Inches(12.3))

    # 11 Uygulama
    s = slide("Uygulama: Streamlit demo", "Ürün")
    bullets(s, ["Tek metin:|iki modelin olasılıkları + güven uyarısı + kararı etkileyen ifadeler",
                "Toplu analiz:|CSV yükle → sınıflandır → grafik → indir",
                "Model başarımı:|tablolar ve grafikler",
                "Sınırlılıklar sekmesi:|kullanıcıyı modelin zayıf yönleri konusunda bilgilendirir",
                "Çalıştırma:|streamlit run app/app.py"], w=Inches(5.6), size=16)
    if (DOCS / "uygulama_ekran.png").exists():
        s.shapes.add_picture(str(DOCS / "uygulama_ekran.png"), Inches(6.4), Inches(1.7), height=Inches(5.0))

    # 12 Sorunlar
    s = slide("Karşılaşılan sorunlar", "Süreç")
    bullets(s, ["Kısayol öğrenme:|nötr = Vikipedi → kaynak bazlı analiz ve zorlu set ile ortaya çıkarıldı",
                "GPU yok:|BERTurk 11 sn/adım → DistilBERTurk 4 sn/adım + dengeli alt küme",
                "7,7 GB RAM:|seyrek matrisler, sıralı eğitim, gereksiz veriyi bellekten silme",
                "Türkçe I/İ:|Python lower() hatalı → özel dönüşüm",
                "Veri sızıntısı:|train ile aynı olan test metinleri çıkarıldı"], size=18)

    # 13 Etik
    s = slide("Etik yönler ve sınırlılıklar", "Sorumlu yapay zeka")
    bullets(s, ["Gizlilik:|kullanıcı adı/URL maskeleme, ham veri depoya yüklenmedi",
                "Yanlılık:|ağız, argo ve çok dilli Türkçe az temsil ediliyor",
                "Yanlış kullanım:|bireyleri izleme veya hakkında otomatik karar verme amacıyla kullanılmamalı → yalnızca toplu eğilim analizi",
                "Şeffaflık:|güven skoru, açıklama ve sınırlılıklar sekmesi",
                "Dürüst raporlama:|%96 doğruluk bağlamıyla birlikte sunulmalı",
                "Enerji:|benzer başarıda hafif model tercih edilmeli"], size=17)

    # 14 Sonuç
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, Hh, NAVY)
    text(s, Inches(0.9), Inches(0.9), Inches(11), Inches(1), "Sonuç", 40, PRGB(255, 255, 255), True)
    text(s, Inches(0.9), Inches(2.1), Inches(11.5), Inches(4), [
        "✓  Çalışan, açıklanabilir bir Türkçe duygu analizi uygulaması",
        f"✓  Klasik ML (makro F1 {f3(svm_f1)}): hızlı, ucuz, yorumlanabilir",
        f"✓  DistilBERTurk ({f3(bert_f1)}): %1 veriyle, Vikipedi kısayoluna daha az bağımlı",
        "!  Yüksek test skoru ≠ gerçek dünyada güvenilirlik",
        "→  Gelecek: gerçek nötr etiketler, görüş tabanlı analiz, GPU ile tam BERTurk"], 22, PRGB(0xE6, 0xEE, 0xF5))
    text(s, Inches(0.9), Inches(6.4), Inches(11), Inches(0.6), f"Teşekkürler · {REPO}", 16, PRGB(0x9F, 0xD8, 0xCF))

    out = DOCS / "Sunum.pptx"
    prs.save(out)
    print("Sunum:", out)


if __name__ == "__main__":
    build_report()
    build_slides()
