"""IndoBERT pada split yang sama dengan baseline. Jalankan di Colab (GPU)."""
from pathlib import Path
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_bengkulu"
(ROOT / "reports").mkdir(exist_ok=True)
NAME = "indobenchmark/indobert-base-p1"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(NAME)

def encode(texts):
    return tok(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)

def predict(model, texts):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            out += model(**encode(texts[i:i + 32])).logits.argmax(1).tolist()
    return out

for task in ["clickbait", "hoax"]:
    if not (DATA / f"{task}_train.csv").exists():
        continue
    torch.manual_seed(42)
    train, val = (pd.read_csv(DATA / f"{task}_{s}.csv") for s in ["train", "val"])
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loader = DataLoader(list(zip(train.text, train.label)), batch_size=16, shuffle=True)
    best, path = -1, ROOT / "models" / f"{task}_indobert"
    for epoch in range(4):
        model.train()
        for texts, labels in loader:
            loss = model(**encode(texts), labels=labels.to(dev)).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
        f1 = f1_score(val.label, predict(model, val.text.tolist()), average="macro")
        print(f"[{task}] epoch {epoch + 1} F1 validasi: {f1:.3f}")
        if f1 > best:
            best = f1
            model.save_pretrained(path)
            tok.save_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(dev)
    for split in ["test", "challenge"]:
        p = DATA / f"{task}_{split}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["pred"] = predict(model, df.text.tolist())
        print(f"\n== {task} | IndoBERT | {split} ==")
        print(classification_report(df.label, df.pred, digits=3, zero_division=0))
        print(confusion_matrix(df.label, df.pred, labels=[0, 1]))
        df[df.label != df.pred].to_csv(ROOT / "reports" / f"{task}_{split}_kesalahan_indobert.csv", index=False)
