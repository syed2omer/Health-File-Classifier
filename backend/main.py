"""Flask routes for the health file classifier."""
import json
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from classifier import classify_document, model_ready
from modality_classifier import classify_modality as classify_scan_modality, model_ready as modality_model_ready
from config import MAX_FILE_BYTES, OLLAMA_MODEL, STORAGE_DIR
from ollama_client import model_available
from qa import answer_question, find_relevant_pages
from storage import delete_document, list_documents, save_document


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_BYTES + 128 * 1024
CORS(app, resources={r"/api/*": {"origins": "*"}})
FEEDBACK_PATH = Path(__file__).resolve().parent / "data" / "feedback.jsonl"


@app.get("/api/health")
def health():
    import os
    return jsonify({
        "status": "ok", "storage": "local",
        "localQwenReady": model_available(),
        "classifierReady": model_ready(), "modalityClassifierReady": modality_model_ready(),
        "classification": "local-tfidf-and-cnn", "answerModel": OLLAMA_MODEL,
    })


@app.get("/api/documents")
def documents():
    return jsonify([
        {"id": doc.get("id"), "originalName": doc.get("originalName"),
         "category": doc.get("category"), "createdAt": doc.get("createdAt"),
         "hasText": bool(doc.get("textPath")), "sizeBytes": doc.get("sizeBytes", 0),
         "modality": doc.get("modality")}
        for doc in list_documents()
    ])


@app.post("/api/classify")
def classify():
    try:
        result = classify_document(
            request.form.get("text", ""),
            request.form.get("filename", "upload"),
        )
        return jsonify(result)
    except (OSError, ValueError) as error:
        app.logger.exception("Local classification failed")
        return jsonify({"error": str(error)}), 500


@app.post("/api/classification-feedback")
def classification_feedback():
    data = request.get_json(silent=True) or {}
    category = str(data.get("category", "")).strip()
    text = " ".join(str(data.get("text", "")).split())[:12000]
    if category not in {"prescription", "lab", "imaging", "immunization", "vision", "allergies", "discharge", "insurance"}:
        return jsonify({"error": "Choose a valid document section."}), 400
    if len(text) < 25:
        return jsonify({"error": "There is not enough extracted text to save as a training example."}), 400
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_PATH.open("a", encoding="utf-8") as feedback_file:
        feedback_file.write(json.dumps({"text": text, "category": category}, ensure_ascii=False) + "\n")
    return jsonify({"saved": True}), 201


@app.post("/api/classify-modality")
def classify_modality_route():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Choose an image or PDF to classify."}), 400
    try:
        result = classify_scan_modality(uploaded.read(), uploaded.filename)
        return jsonify(result)
    except ValueError as error:
        return jsonify({"error": str(error)}), 415
    except RuntimeError as error:
        return jsonify({"error": str(error), "needsReview": True}), 503
    except OSError as error:
        app.logger.exception("Scan modality classification failed")
        return jsonify({"error": str(error), "needsReview": True}), 500

@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question or len(question) > 1000:
        return jsonify({"error": "Enter a question under 1000 characters."}), 400
    excerpts = find_relevant_pages(question, str(data.get("documentId", "")))
    if not excerpts:
        return jsonify({"answer": "I could not find readable text in the selected saved documents."})
    try:
        return jsonify({"answer": answer_question(question, excerpts)})
    except RuntimeError as error:
        app.logger.warning("Question answering failed: %s", error)
        return jsonify({"error": str(error)}), 502


@app.post("/api/documents")
def upload():
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "Choose a file to upload."}), 400
    try:
        record = save_document(
            file,
            request.form.get("category", ""),
            request.form.get("extractedText", ""),
            request.form.get("modality", ""),
        )
        app.logger.info("Saved %s in %s (%s bytes)", record["originalName"], record["category"], record["sizeBytes"])
        return jsonify(record), 201
    except ValueError as error:
        return jsonify({"error": str(error)}), 415
    except OverflowError as error:
        return jsonify({"error": str(error)}), 413


@app.delete("/api/documents/<document_id>")
def delete(document_id):
    result = delete_document(document_id)
    if result is None:
        return jsonify({"error": "File was not found."}), 404
    app.logger.info("Deleted %s (%s)", result["originalName"], result["id"])
    return jsonify({"deleted": True, **result})


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "File exceeds the 20 MB limit."}), 413


if __name__ == "__main__":
    print("Python file storage is running at http://127.0.0.1:8081")
    print(f"Uploaded files are saved under: {STORAGE_DIR}")
    print("Keep this window open while using the demo. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=8081, debug=False)
