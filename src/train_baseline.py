"""TF-IDF + Logistic Regression vs Naive Bayes, terpisah per modul."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed_bengkulu"
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)

for task in ["clickbait", "hoax"]:
    if not (DATA / f"{task}_train.csv").exists():
        print(f"[{task}] data belum cukup, dilewati")
        continue
    train, val = (pd.read_csv(DATA / f"{task}_{s}.csv") for s in ["train", "val"])
    models = {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "naive_bayes": MultinomialNB(),
    }
    scores = {}
    for name, clf in models.items():
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), clf)
        pipe.fit(train.text, train.label)
        scores[name] = (f1_score(val.label, pipe.predict(val.text), average="macro"), pipe)
        print(f"[{task}] {name} F1 validasi: {scores[name][0]:.3f}")
    best = max(scores, key=lambda n: scores[n][0])
    pipe = scores[best][1]
    joblib.dump(pipe, ROOT / "models" / f"{task}_baseline.joblib")

    for split in ["test", "challenge"]:
        path = DATA / f"{task}_{split}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["pred"] = pipe.predict(df.text)
        print(f"\n== {task} | {best} | {split} ==")
        print(classification_report(df.label, df.pred, digits=3, zero_division=0))
        print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(df.label, df.pred, labels=[0, 1]))
        err = df[df.label != df.pred].copy()
        err["jenis"] = err.pred.map({1: "FP", 0: "FN"})
        err.to_csv(ROOT / "reports" / f"{task}_{split}_kesalahan.csv", index=False)
