import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

app = Flask(__name__, template_folder="templates")

MODEL_LABELS = {
    "tfidf_logreg": "Model Utama (Logistic Regression)",
    "tfidf_nb": "Model Pembanding (Naive Bayes)",
}


def load_baseline_models():
    models = {}
    for name in ["tfidf_logreg", "tfidf_nb"]:
        p = MODELS_DIR / f"{name}.joblib"
        if p.exists():
            models[name] = joblib.load(p)
    return models


BASELINE_MODELS = load_baseline_models()


def explain_title(vec, clf, text: str, pred: int, prob: float):
    reasons = []
    lower_t = text.lower()

    # Cek pola bahasa umum yang sering memengaruhi penilaian
    if "!" in text:
        reasons.append("Terdapat tanda seru (!) yang memberi kesan emosional atau dramatis.")
    if any(k in lower_t for k in ["ini ", "begini ", "ternyata", "rahasia", "bikin", "wajib tahu", "gila", "syaratnya", "rinciannya"]):
        reasons.append("Mengandung frasa pancingan atau kata penunjuk (seperti 'ini', 'begini', 'bikin') yang sering muncul di judul clickbait.")
    if not reasons:
        if pred == 1:
            reasons.append("Susunan kata pada judul mirip dengan pola judul yang cenderung membuat pembaca penasaran sebelum membuka isi berita.")
        else:
            reasons.append("Judul menyampaikan informasi secara langsung dan netral tanpa gaya bahasa yang berlebihan.")

    # Cari kata paling berpengaruh dari bobot model (khusus Logistic Regression)
    top_words = []
    if hasattr(clf, "coef_") and hasattr(vec, "get_feature_names_out"):
        X_vec = vec.transform([text])
        nz_idx = X_vec.nonzero()[1]
        feat_names = vec.get_feature_names_out()
        coefs = clf.coef_[0]
        scored = [(feat_names[i], float(coefs[i])) for i in nz_idx]
        if pred == 1:
            scored = sorted([s for s in scored if s[1] > 0], key=lambda x: x[1], reverse=True)[:4]
        else:
            scored = sorted([s for s in scored if s[1] < 0], key=lambda x: x[1])[:4]
        top_words = [w for w, _ in scored]

    # Kategori keyakinan
    pct = round(prob * 100)
    if pred == 1:
        if pct >= 75:
            level = "Tinggi"
            summary = "Model sangat yakin judul ini bergaya memancing klik (clickbait)."
        elif pct >= 55:
            level = "Sedang"
            summary = "Judul ini cenderung terindikasi clickbait, tetapi masih berada di batas wajar sehingga perlu dibaca isinya terlebih dahulu."
        else:
            level = "Rendah (Batas Ragu)"
            summary = "Skor berada tipis di atas 50%. Model agak ragu dan sebaiknya tidak langsung disimpulkan tanpa membaca isi berita."
    else:
        conf_inf = 100 - pct
        if conf_inf >= 75:
            level = "Tinggi"
            summary = "Model cukup yakin judul ini informatif dan menyampaikan inti berita dengan jelas."
        else:
            level = "Sedang"
            summary = "Judul ini cenderung informatif, meski tetap ada sedikit kemiripan gaya bahasa dengan judul clickbait."

    return {
        "prob_pct": pct,
        "confidence_level": level,
        "summary": summary,
        "reasons": reasons,
        "top_words": top_words,
    }


def predict_title(model_key: str, text: str):
    artifact = BASELINE_MODELS.get(model_key) or next(iter(BASELINE_MODELS.values()), None)
    if artifact is None:
        raise FileNotFoundError("File model belum ditemukan.")

    cleaned = text.strip()
    if isinstance(artifact, dict):
        vec = artifact.get("vectorizer") or artifact.get("tfidf")
        clf = artifact.get("model") or artifact.get("classifier")
        X = vec.transform([cleaned])
        pred = int(clf.predict(X)[0])
        prob = float(clf.predict_proba(X)[0][1]) if hasattr(clf, "predict_proba") else float(pred)
        info = explain_title(vec, clf, cleaned, pred, prob)
        return pred, prob, info

    pred = int(artifact.predict([cleaned])[0])
    prob = float(artifact.predict_proba([cleaned])[0][1]) if hasattr(artifact, "predict_proba") else float(pred)
    info = explain_title(None, artifact, cleaned, pred, prob)
    return pred, prob, info


def load_reports():
    comp_rows = []
    final_csv = REPORTS_DIR / "final_model_comparison.csv"
    base_csv = REPORTS_DIR / "baseline_comparison_summary.csv"
    ib_json = MODELS_DIR / "indobert/indobert_3seeds_summary.json"

    name_map = {
        "tfidf_logreg": "Model Utama (Logistic Regression)",
        "tfidf_nb": "Model Pembanding (Naive Bayes)",
        "indobert-base-p1 (3 seeds: 42, 100, 2026)": "IndoBERT (Model Lanjutan)",
    }
    split_map = {
        "VAL (CLICK-ID)": "Validasi Nasional (CLICK-ID)",
        "TEST (CLICK-ID)": "Uji Nasional (CLICK-ID)",
        "LOCAL TEST (Bengkulu)": "Uji Lokal (Bengkulu)",
    }

    raw_rows = []
    if final_csv.exists():
        raw_rows = pd.read_csv(final_csv).to_dict(orient="records")
    elif base_csv.exists():
        raw_rows = pd.read_csv(base_csv).to_dict(orient="records")
        if ib_json.exists():
            df_ib = pd.DataFrame(json.loads(ib_json.read_text(encoding="utf-8")))
            for prefix, split_name in [
                ("val", "VAL (CLICK-ID)"),
                ("test", "TEST (CLICK-ID)"),
                ("bengkulu", "LOCAL TEST (Bengkulu)"),
            ]:
                raw_rows.append({
                    "Model": "indobert-base-p1 (3 seeds: 42, 100, 2026)",
                    "Split": split_name,
                    "Macro-P": f"{df_ib[f'{prefix}_p'].mean():.4f} ± {df_ib[f'{prefix}_p'].std():.4f}",
                    "Macro-R": f"{df_ib[f'{prefix}_r'].mean():.4f} ± {df_ib[f'{prefix}_r'].std():.4f}",
                    "Macro-F1": f"{df_ib[f'{prefix}_f1'].mean():.4f} ± {df_ib[f'{prefix}_f1'].std():.4f}",
                })

    for r in raw_rows:
        comp_rows.append({
            "model": name_map.get(r.get("Model", ""), r.get("Model", "")),
            "split": split_map.get(r.get("Split", ""), r.get("Split", "")),
            "p": r.get("Macro-P", ""),
            "r": r.get("Macro-R", ""),
            "f1": r.get("Macro-F1", ""),
        })

    err_rows = []
    err_csv = REPORTS_DIR / "error_analysis_bengkulu_tfidf_logreg.csv"
    if err_csv.exists():
        df_err = pd.read_csv(err_csv)
        for _, row in df_err.head(60).iterrows():
            ct = str(row.get("case_type", ""))
            kind = "fn" if ct.startswith("FN") else "fp"
            label_id = "Terlewat (Seharusnya Clickbait)" if kind == "fn" else "Terlalu Curiga (Seharusnya Informatif)"
            prob_val = row.get("prob_clickbait", "")
            prob_pct = f"{round(float(prob_val) * 100)}%" if pd.notna(prob_val) and prob_val != "" else "-"
            err_rows.append({
                "title": row.get("title", ""),
                "source": row.get("source", "-"),
                "kind": kind,
                "label": label_id,
                "prob_pct": prob_pct,
            })

    return comp_rows, err_rows


@app.route("/")
def index():
    comp_rows, err_rows = load_reports()
    models_ui = [{"key": k, "label": MODEL_LABELS.get(k, k)} for k in BASELINE_MODELS.keys()]
    return render_template(
        "index.html",
        models_ui=models_ui,
        comp_rows=comp_rows,
        err_rows=err_rows,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "").strip()
    model_key = data.get("model") or "tfidf_logreg"
    if not title:
        return jsonify({"error": "Silakan masukkan judul berita terlebih dahulu."}), 400
    try:
        pred, prob, info = predict_title(model_key, title)
        return jsonify({
            "model_label": MODEL_LABELS.get(model_key, model_key),
            "label": pred,
            "label_text": "Terindikasi Clickbait" if pred == 1 else "Judul Informatif",
            "prob_pct": info["prob_pct"],
            "confidence_level": info["confidence_level"],
            "summary": info["summary"],
            "reasons": info["reasons"],
            "top_words": info["top_words"],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
