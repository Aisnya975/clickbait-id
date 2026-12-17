"""Bersihkan, hapus duplikat, lalu split 70/15/15 untuk tiap modul."""
import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed_bengkulu"
OUT.mkdir(parents=True, exist_ok=True)

# Penanda cek fakta dibuang agar model tidak sekadar menghafal label "[HOAKS]"
TAG = re.compile(r"^\s*(\[[^\]]*(hoa|cek|fakta|salah|disinformasi)[^\]]*\]|(cek fakta|hoaks?)\s*[:\-])\s*", re.I)

def key(s):
    return re.sub(r"\W+", " ", str(s).lower()).strip()

def read(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.rename(columns={"title": "text", "judul": "text", "label": "label_clickbait"})
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.replace(TAG, "", regex=True).str.strip()
    df["key"] = df["text"].map(key)
    return df

data = read(ROOT / "data" / "bengkulu_hoax_clickbait.csv")
challenge_path = ROOT / "data" / "local_test" / "bengkulu_test_labeled.csv"
challenge = read(challenge_path) if challenge_path.exists() else None

for task in ["clickbait", "hoax"]:
    col = f"label_{task}"
    if challenge is not None and col in challenge:
        c = challenge.dropna(subset=[col]).drop_duplicates("key")
        c.assign(label=c[col].astype(int))[["text", "label"]].to_csv(OUT / f"{task}_challenge.csv", index=False)
    if col not in data:
        continue
    d = data.dropna(subset=[col]).copy()
    d["label"] = d[col].astype(int)
    assert d["label"].isin([0, 1]).all(), f"{col} hanya boleh 0 atau 1"
    conflict = d.groupby("key")["label"].nunique()
    d = d[~d["key"].isin(conflict[conflict > 1].index)].drop_duplicates("key")
    if challenge is not None:
        d = d[~d["key"].isin(challenge["key"])]
    print(f"\n[{task}] {len(d)} data, per label: {d.label.value_counts().to_dict()}")
    if d.label.nunique() < 2 or d.label.value_counts().min() < 10:
        print("  Dilewati: tiap label minimal 10 data.")
        continue
    train, rest = train_test_split(d, test_size=0.3, stratify=d.label, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=42)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["text", "label"]].to_csv(OUT / f"{task}_{name}.csv", index=False)
