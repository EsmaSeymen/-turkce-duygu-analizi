"""DistilBERTurk (dbmdz/distilbert-base-turkish-cased) ince ayarı — derin öğrenme modeli.

Not: Tam BERTurk (110M parametre) bu CPU makinede adım başına ~11 sn sürdüğü için
damıtılmış (distilled, 6 katmanlı) Türkçe BERT kullanıldı (~4 sn/adım).

GPU olmadığı için (CPU) sınıf başına dengeli bir alt küme ile eğitilir.
Çıktılar: models/berturk/, reports/results/bert_results.json, karışıklık matrisi.
"""
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import FIG, LABELS, MODELS, RESULTS, SEED, eval_subset, load_splits
from train_classical import evaluate, plot_cm

BASE = "dbmdz/distilbert-base-turkish-cased"
PER_CLASS = 1500      # sınıf başına eğitim örneği (CPU sınırı)
MAX_LEN = 48          # medyan 12 kelime; 48 token metinlerin büyük çoğunluğunu kapsar
BATCH, EPOCHS, LR = 16, 2, 5e-5
L2I = {l: i for i, l in enumerate(LABELS)}


def batches(texts, tok, labels=None, shuffle=False):
    idx = list(range(len(texts)))
    def collate(b):
        enc = tok([texts[i] for i in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[i] for i in b])
        return enc
    g = torch.Generator().manual_seed(SEED)
    return DataLoader(idx, batch_size=BATCH, shuffle=shuffle, collate_fn=collate, generator=g)


@torch.no_grad()
def predict(model, tok, texts):
    model.eval()
    out = []
    for enc in batches(texts, tok):
        out.append(model(**enc).logits.argmax(-1).numpy())
    return [LABELS[i] for i in np.concatenate(out)]


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train, test = load_splits()
    sub = eval_subset(test)
    tr = train.groupby("label").sample(n=PER_CLASS, random_state=SEED)
    tr = tr.sample(frac=1, random_state=SEED)
    texts, y = tr["text"].tolist(), tr["label"].map(L2I).tolist()
    del train  # RAM tasarrufu (7.7 GB makine)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    loader = batches(texts, tok, y, shuffle=True)
    total = len(loader) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    t0, step, losses = time.time(), 0, []
    for ep in range(EPOCHS):
        model.train()
        for enc in loader:
            loss = model(**enc).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1; losses.append(loss.item())
            if step % 20 == 0:
                print(f"epoch {ep+1} adım {step}/{total} kayıp={np.mean(losses[-20:]):.4f} "
                      f"geçen={time.time()-t0:.0f}sn", flush=True)
    fit_s = time.time() - t0

    t0 = time.time()
    pred = predict(model, tok, sub["text"].tolist())
    pred_ms = (time.time() - t0) / len(sub) * 1000
    res = {"DistilBERTurk (ince ayar)": {
        "egitim_ornegi": len(tr), "epoch": EPOCHS, "max_len": MAX_LEN,
        "egitim_suresi_sn": round(fit_s, 1), "tahmin_ms_ornek": round(pred_ms, 3),
        "kayip_egrisi": [round(float(np.mean(losses[i:i+20])), 4) for i in range(0, len(losses), 20)],
        "alt_kume_test": evaluate(sub["label"], pred),
    }}
    sub = sub.assign(pred=pred)
    res["DistilBERTurk (ince ayar)"]["kaynak_bazli"] = {
        k: {"n": len(g), "accuracy": round(float((g["label"] == g["pred"]).mean()), 4)}
        for k, g in sub.groupby("dataset")}
    (RESULTS / "bert_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_cm(sub["label"], pred, "DistilBERTurk (ince ayar)", FIG / "06_cm_bert.png")
    model.save_pretrained(MODELS / "berturk"); tok.save_pretrained(MODELS / "berturk")
    print(json.dumps({k: v for k, v in res["DistilBERTurk (ince ayar)"].items() if k != "kayip_egrisi"},
                     ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
