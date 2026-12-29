"""Local TF-IDF document classifier. No Groq request is made here."""
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "models" / "document_classifier.joblib"
_model = None


def model_ready():
    return MODEL_PATH.is_file()


def _get_model():
    global _model
    if _model is None and model_ready():
        _model = joblib.load(MODEL_PATH)
    return _model


def classify_document(text, filename=""):
    clean_text = (text or "").strip()
    model = _get_model()
    if not clean_text:
        return {"category": "unknown", "confidence": 0, "needsReview": True,
                "reason": "No readable text was extracted."}
    if model is None:
        return {"category": "unknown", "confidence": 0, "needsReview": True,
                "reason": "Local model is not trained yet. Add the CSV and run train-model.bat."}

    probabilities = model.predict_proba([clean_text])[0]
    ranked = probabilities.argsort()[::-1]
    best_index = int(ranked[0])
    category = str(model.classes_[best_index])
    confidence = float(probabilities[best_index])
    predicted_category = category
    second_confidence = float(probabilities[ranked[1]]) if len(ranked) > 1 else 0.0
    second_category = str(model.classes_[ranked[1]]) if len(ranked) > 1 else None
    needs_review = (
        category == "unknown"
        or confidence < 0.65
        or confidence - second_confidence < 0.15
    )
    return {
        "category": "unknown" if needs_review else category,
        "predictedCategory": predicted_category,
        "confidence": round(confidence, 4),
        "secondCategory": second_category,
        "secondConfidence": round(second_confidence, 4),
        "needsReview": needs_review,
        "reason": "Local TF-IDF classifier" if not needs_review else "Prediction confidence is too low or ambiguous.",
    }
