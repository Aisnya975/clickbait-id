from pathlib import Path
import re
import joblib
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

app = Flask(__name__, template_folder="templates")


def load_model_bundle(path: Path):
    if not path.exists():
        return None
    art = joblib.load(path)
    if isinstance(art, dict):
        vec = art.get("vectorizer") or art.get("tfidf")
        clf = art.get("model") or art.get("classifier")
        if vec is not None and clf is not None:
            return vec, clf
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


def extract_top_terms(vec, clf, text: str, pred: int, top_k: int = 5):
    try:
        feature_names = vec.get_feature_names_out()
        X_row = vec.transform([text])
        nz_cols = X_row.nonzero()[1]
        if len(nz_cols) == 0:
            return []

        scored = []
        if hasattr(clf, "coef_"):
            weights = clf.coef_[0]
            for idx in nz_cols:
                w = float(weights[idx]) * float(X_row[0, idx])
                if (pred == 1 and w > 0) or (pred == 0 and w < 0):
                    scored.append((abs(w), str(feature_names[idx])))
        elif hasattr(clf, "feature_log_prob_") and clf.feature_log_prob_.shape[0] >= 2:
            diff = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            for idx in nz_cols:
                w = float(diff[idx]) * float(X_row[0, idx])
                if (pred == 1 and w > 0) or (pred == 0 and w < 0):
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


def run_inference(task: str, algo: str, text: str):
    task_models = MODEL_REGISTRY.get(task, {})
    bundle = task_models.get(algo) or next((v for v in task_models.values() if v is not None), None)
    if bundle is None:
        return None, f"Model untuk mode '{task}' belum tersedia di folder models/."

    vec, clf = bundle
    clean_text = text.strip()
    X = vec.transform([clean_text])
    pred = int(clf.predict(X)[0])
    prob = float(clf.predict_proba(X)[0][1]) if hasattr(clf, "predict_proba") else float(pred)
    pct = round(prob * 100)

    if pct >= 75:
        risk_level = "Tinggi"
    elif pct >= 45:
        risk_level = "Sedang"
    else:
        risk_level = "Rendah"

    if task == "hoax":
        label_text = "Terindikasi Pola Hoax" if pred == 1 else "Cenderung Valid / Wajar"
        summary = (
            "Teks menunjukkan kemiripan pola bahasa dengan data berindikasi hoax/misinformasi pada data latih."
            if pred == 1
            else "Teks cenderung menyerupai pola bahasa informasi yang lebih wajar/terverifikasi pada data latih."
        )
        advice = "Periksa kembali ke sumber berita resmi, lembaga terkait, atau kanal klarifikasi fakta sebelum membagikan informasi."
    else:
        label_text = "Terindikasi Clickbait" if pred == 1 else "Judul Informatif"
        summary = (
            "Judul memiliki pola bahasa yang cenderung memancing rasa penasaran atau klik berlebihan."
            if pred == 1
            else "Judul cenderung menyampaikan pokok informasi secara langsung dan lugas."
        )
        advice = "Baca isi berita secara utuh agar tidak menyimpulkan konteks hanya dari judul yang memancing klik."

    reasons = []
    lower_t = clean_text.lower()
    word_count = len(re.findall(r"\b\w+\b", clean_text))

    if word_count < 5:
        reasons.append(f"Teks relatif singkat ({word_count} kata), sehingga konteks pola bahasa yang terbaca model terbatas.")
    else:
        reasons.append(f"Teks terdiri dari {word_count} kata dan dianalisis menggunakan representasi n-gram TF-IDF.")

    if "!" in clean_text or "?" in clean_text:
        reasons.append("Mengandung tanda seru (!) atau tanda tanya (?) yang sering memperkuat kesan dramatis atau memancing rasa ingin tahu.")

    if any(k in lower_t for k in ["hoax", "bohong", "viral", "ternyata", "rahasia", "wajib tahu", "ini ", "begini ", "mengejutkan", "heboh"]):
        reasons.append("Ditemukan kata atau frasa pemicu/klaim yang umum muncul pada teks sensasional maupun narasi menyesatkan.")

    top_terms = extract_top_terms(vec, clf, clean_text, pred, top_k=5)
    if top_terms:
        reasons.append("Kata/frasa paling dominan memengaruhi keputusan model: " + ", ".join(f'"{t}"' for t in top_terms) + ".")

    return {
        "task": task,
        "algo": algo,
        "label": pred,
        "label_text": label_text,
        "risk_level": risk_level,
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
    app.run(host="127.0.0.1", port=5000, debug=True)
