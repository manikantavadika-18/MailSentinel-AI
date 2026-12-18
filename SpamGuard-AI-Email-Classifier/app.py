import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"
STOP_WORDS = set(ENGLISH_STOP_WORDS)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
_resources = None

def preprocess_text(message: str) -> str:
    """Keep preprocessing identical to the training script."""
    message = str(message).lower()
    message = re.sub(r"[^a-zA-Z\s]", " ", message)
    tokens = message.split()
    tokens = [word for word in tokens if word not in STOP_WORDS]
    return " ".join(tokens)

def load_resources():
    global _resources
    if _resources is None:
        missing = [p.name for p in (MODEL_PATH, VECTORIZER_PATH) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing model file(s): " + ", ".join(missing) +
                ". Run `python train_model.py` first."
            )
        _resources = (joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH))
    return _resources

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/health")
def health():
    present = MODEL_PATH.is_file() and VECTORIZER_PATH.is_file()
    return jsonify({
        "status": "ok" if present else "model_files_missing",
        "message": "SpamGuard API is ready." if present else "Train the model first.",
        "model_files_present": present
    }), (200 if present else 503)

@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Please enter a message to check."}), 400
    try:
        model, vectorizer = load_resources()
        cleaned = preprocess_text(message)
        features = vectorizer.transform([cleaned])
        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities)) * 100
        label = "Spam" if prediction == 1 else "Ham"
        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 2),
            "message": "This message looks suspicious." if prediction == 1
                       else "This message looks like a legitimate message."
        })
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 500

@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Endpoint not found."}), 404

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
