from pathlib import Path
import re
import joblib
from flask import Flask, jsonify, render_template, request
import os

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

THRESHOLDS = {
    "hoax": 0.78,       # lebih ketat supaya berita valid tidak mudah kena vonis hoax
    "clickbait": 0.55,
}

app = Flask(__name__, template_folder="templates")


def load_model_bundle(path: Path):
    if not path.exists():
        return None
    art = joblib.load(path)
    if isinstance(art, dict):
        vec = art.get("vectorizer") or art.get("tfidf")
        clf = art.get("model") or art.get("classifier")
        thr = art.get("threshold")
        if vec is not None and clf is not None:
            return vec, clf, thr
    return None


MODEL_REGISTRY = {
    "hoax": {
        "logreg": load_model_bundle(MODELS_DIR / "hoax_tfidf_logreg.joblib"),
        "nb": load_model_bundle(MODELS_DIR / "hoax_tfidf_nb.joblib"),
    },
    "clickbait": {
        "logreg": load_model_bundle(MODELS_DIR / "tfidf_logreg.joblib"),
        "nb": load_model_bundle(MODELS_DIR / "tfidf_nb.joblib"),
    },
}


def _unwrap_estimator(clf):
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        first = clf.calibrated_classifiers_[0]
        if hasattr(first, "estimator"):
            return first.estimator
        if hasattr(first, "base_estimator"):
            return first.base_estimator
    if hasattr(clf, "estimator"):
        return clf.estimator
    return clf


def extract_top_terms(vec, clf, text: str, target_class: int, top_k: int = 5):
    try:
        feature_names = vec.get_feature_names_out()
        X_row = vec.transform([text])
        nz_cols = X_row.nonzero()[1]
        if len(nz_cols) == 0:
            return []

        est = _unwrap_estimator(clf)
        scored = []

        if hasattr(est, "coef_"):
            weights = est.coef_[0]
            for idx in nz_cols:
                w = float(weights[idx]) * float(X_row[0, idx])
                if (target_class == 1 and w > 0) or (target_class == 0 and w < 0):
                    scored.append((abs(w), str(feature_names[idx])))
        elif hasattr(est, "feature_log_prob_") and est.feature_log_prob_.shape[0] >= 2:
            diff = est.feature_log_prob_[1] - est.feature_log_prob_[0]
            for idx in nz_cols:
                w = float(diff[idx]) * float(X_row[0, idx])
                if (target_class == 1 and w > 0) or (target_class == 0 and w < 0):
                    scored.append((abs(w), str(feature_names[idx])))

        scored.sort(key=lambda x: x[0], reverse=True)
        terms = []
        for _, term in scored:
            if term not in terms:
                terms.append(term)
            if len(terms) >= top_k:
                break
        return terms
    except Exception:
        return []


def normalize_text(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[@#]\w+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def run_inference(task: str, algo: str, text: str):
    task_models = MODEL_REGISTRY.get(task, {})
    bundle = task_models.get(algo) or next((v for v in task_models.values() if v is not None), None)
    if bundle is None:
        return None, f"Model untuk mode '{task}' belum tersedia di folder models/."

    vec, clf, saved_thr = bundle
    thr = float(saved_thr) if saved_thr is not None else THRESHOLDS.get(task, 0.55)
    verify_low = 0.40
    raw_text = text.strip()
    clean_text = normalize_text(raw_text)
    X = vec.transform([clean_text])

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)[0]
        prob = float(proba[1]) if len(proba) > 1 else float(proba[0])
    else:
        prob = float(clf.predict(X)[0])

    pct = round(prob * 100)

    if prob >= thr:
        label = 1
        label_text = "Terindikasi Pola Hoax" if task == "hoax" else "Terindikasi Clickbait"
        risk_level = "Tinggi" if pct >= 75 else "Sedang"
    elif prob >= verify_low:
        label = 2
        label_text = "Perlu Verifikasi Lanjutan"
        risk_level = "Sedang"
    else:
        label = 0
        label_text = "Cenderung Valid / Wajar" if task == "hoax" else "Judul Informatif"
        risk_level = "Rendah"

    if task == "hoax":
        if label == 1:
            summary = "Teks menunjukkan kemiripan pola bahasa dengan data berindikasi hoax/misinformasi pada data latih."
        elif label == 2:
            summary = "Skor berada di zona ambang (perlu verifikasi); pola bahasa belum cukup kuat untuk disimpulkan."
        else:
            summary = "Teks cenderung menyerupai pola bahasa informasi yang lebih wajar/terverifikasi pada data latih."
        advice = "Periksa kembali ke sumber berita resmi, lembaga terkait, atau kanal klarifikasi fakta sebelum membagikan informasi."
    else:
        if label == 1:
            summary = "Judul memiliki pola bahasa yang cenderung memancing rasa penasaran atau klik berlebihan."
        elif label == 2:
            summary = "Judul berada di zona ambang gaya bahasa; periksa isi artikel untuk memastikan kejelasannya."
        else:
            summary = "Judul cenderung menyampaikan pokok informasi secara langsung dan lugas."
        advice = "Baca isi berita secara utuh agar tidak menyimpulkan konteks hanya dari judul yang memancing klik."

    reasons = []
    word_count = len(re.findall(r"\b\w+\b", raw_text))

    if word_count < 5:
        reasons.append(f"Teks relatif singkat ({word_count} kata), sehingga konteks pola bahasa yang terbaca model terbatas.")
    else:
        reasons.append(f"Teks terdiri dari {word_count} kata dan dianalisis menggunakan representasi n-gram TF-IDF (ambang: {round(thr * 100)}%).")

    if "!" in raw_text or "?" in raw_text:
        reasons.append("Mengandung tanda seru (!) atau tanda tanya (?) yang sering memperkuat kesan dramatis atau memancing rasa ingin tahu.")

    if any(k in clean_text for k in ["hoax", "bohong", "viral", "ternyata", "rahasia", "wajib tahu", "ini ", "begini ", "mengejutkan", "heboh"]):
        reasons.append("Ditemukan kata atau frasa pemicu/klaim yang umum muncul pada teks sensasional maupun narasi menyesatkan.")

    term_target = 1 if label == 1 else 0
    top_terms = extract_top_terms(vec, clf, clean_text, term_target, top_k=5)
    if top_terms:
        reasons.append("Kata/frasa paling dominan memengaruhi keputusan model: " + ", ".join(f'"{t}"' for t in top_terms) + ".")

    return {
        "task": task,
        "algo": algo,
        "label": label,
        "label_text": label_text,
        "risk_level": risk_level,
        "threshold_pct": round(thr * 100),
        "prob_pct": pct,
        "summary": summary,
        "top_terms": top_terms,
        "reasons": reasons,
        "advice": advice,
    }, None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("title") or payload.get("text") or "").strip()
    task = payload.get("task") or "hoax"
    algo = payload.get("algo") or "logreg"

    if not text:
        return jsonify({"error": "Silakan masukkan teks atau judul berita terlebih dahulu."}), 400

    result, err = run_inference(task, algo, text)
    if err:
        return jsonify({"error": err}), 503

    return jsonify(result)



if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

