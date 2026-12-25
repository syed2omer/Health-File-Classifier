"""Confidence-aware inference for the local scan-modality CNN."""
import importlib.util
import json
from io import BytesIO
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
MODEL_PATH = BACKEND_DIR / "models" / "modality_classifier.keras"
METADATA_PATH = BACKEND_DIR / "models" / "modality_classifier_metadata.json"
DEFAULT_CLASSES = ["CT", "MRI", "US", "XRAY"]
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
CONFIDENCE_THRESHOLD = 0.70
MARGIN_THRESHOLD = 0.15
MAX_PDF_PAGES = 8

_model = None
_metadata = None


def model_ready():
    try:
        tensorflow_available = importlib.util.find_spec("tensorflow") is not None
    except (ImportError, ValueError):
        tensorflow_available = False
    return MODEL_PATH.is_file() and tensorflow_available


def _load_model():
    global _model, _metadata
    if not MODEL_PATH.is_file():
        raise RuntimeError("The scan CNN has not been trained. Run backend\\train-modality-model.bat.")
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError("TensorFlow is missing. Run backend\\install-vision-deps.bat.") from error

    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        if METADATA_PATH.is_file():
            _metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        else:
            _metadata = {"classes": DEFAULT_CLASSES, "inputSize": [128, 128]}
    return _model


def _class_names():
    if _metadata is None:
        return DEFAULT_CLASSES
    names = _metadata.get("classes", DEFAULT_CLASSES)
    if not isinstance(names, list) or not names:
        return DEFAULT_CLASSES
    return [str(name) for name in names]


def _predict_image(image):
    import numpy as np
    from PIL import Image

    model = _load_model()
    width, height = model.input_shape[2], model.input_shape[1]
    if not width or not height:
        width, height = 128, 128
    image = image.convert("RGB").resize((int(width), int(height)), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32)[None, ...]
    probabilities = model.predict(pixels, verbose=0)[0]
    names = _class_names()
    if len(probabilities) != len(names):
        raise RuntimeError("The saved CNN labels do not match its output layer.")

    ranked = np.argsort(probabilities)[::-1]
    best_index = int(ranked[0])
    second_score = float(probabilities[int(ranked[1])]) if len(ranked) > 1 else 0.0
    confidence = float(probabilities[best_index])
    margin = confidence - second_score
    return {
        "modality": names[best_index],
        "confidence": confidence,
        "margin": margin,
        "needsReview": confidence < CONFIDENCE_THRESHOLD or margin < MARGIN_THRESHOLD,
    }


def _images_from_upload(content, filename):
    from PIL import Image

    suffix = Path(filename).suffix.lower()
    if suffix in ALLOWED_IMAGE_SUFFIXES:
        try:
            with Image.open(BytesIO(content)) as image:
                return [image.copy()]
        except Exception as error:
            raise ValueError("The uploaded image could not be opened.") from error
    if suffix != ".pdf":
        raise ValueError("The scan CNN supports PDF, JPG, JPEG, PNG, and BMP files.")

    try:
        import fitz
    except ImportError as error:
        raise RuntimeError("PDF scan support is missing. Run backend\\install-vision-deps.bat.") from error

    pages = []
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            for page_index in range(min(len(document), MAX_PDF_PAGES)):
                page = document.load_page(page_index)
                pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                pages.append(Image.open(BytesIO(pixmap.tobytes("png"))).copy())
    except Exception as error:
        raise ValueError("The uploaded PDF could not be rendered for scan classification.") from error

    if not pages:
        raise ValueError("The PDF has no pages to classify.")
    return pages


def classify_modality(content, filename):
    """Return an imaging modality or ask for manual review."""
    if not content:
        raise ValueError("The uploaded file is empty.")
    if not model_ready():
        if not MODEL_PATH.is_file():
            raise RuntimeError("The scan CNN has not been trained. Run backend\\train-modality-model.bat.")
        raise RuntimeError("TensorFlow is missing. Run backend\\install-vision-deps.bat.")

    images = _images_from_upload(content, filename)
    predictions = [_predict_image(image) for image in images]
    confident = [item for item in predictions if not item["needsReview"]]
    confident_labels = {item["modality"] for item in confident}

    if len(confident_labels) > 1:
        return {
            "modality": "unknown",
            "confidence": round(max(item["confidence"] for item in confident), 4),
            "needsReview": True,
            "reason": "The PDF appears to contain more than one scan modality.",
        }

    if confident:
        label = confident[0]["modality"]
        matching = [item for item in confident if item["modality"] == label]
        confidence = sum(item["confidence"] for item in matching) / len(matching)
        return {
            "modality": label,
            "confidence": round(confidence, 4),
            "needsReview": False,
            "reason": "Local CNN modality classification.",
        }

    best = max(predictions, key=lambda item: item["confidence"])
    return {
        "modality": "unknown",
        "confidence": round(best["confidence"], 4),
        "needsReview": True,
        "reason": "The scan CNN was not confident enough; choose the section manually.",
    }