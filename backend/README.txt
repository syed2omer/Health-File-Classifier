PYTHON LOCAL FILE STORAGE, CLASSIFICATION, AND Q&A

This demo uses a local TF-IDF classifier for document sorting and Groq only for question answering.

TRAIN THE LOCAL CLASSIFIER
1. Put your dataset at backend/data/medical_documents.csv. It must contain text and category columns. See backend/data/README.txt.
2. Double-click backend/train-model.bat. It reads the CSV in a memory-conscious way, samples up to 2,500 examples per known class, holds out data for evaluation, and writes backend/models/document_classifier.joblib.
3. If training stops on unmapped labels, inspect the printed label names and map them deliberately in train_model.py. The project has eight sections; labels such as generic hospital records or doctor notes are ambiguous and should not be guessed into a folder.
4. Restart backend/start-backend.bat after training. The page shows whether the local model is ready.

The 170 MB dataset and generated model are excluded from Git. Keep both in the folders above on your computer.

BACKEND MODULES
- main.py: Flask API routes.
- classifier.py: loads the trained local model and makes a confidence-aware prediction.
- train_model.py: trains TF-IDF plus Logistic Regression and reports held-out metrics.
- groq_client.py: shared Groq API requests, used for Q&A only.
- qa.py: selects relevant pages and answers questions.
- storage.py: saves/deletes originals, extracted text, and metadata.
- config.py: shared paths, categories, and model settings.

PDF text extraction and image OCR happen in the browser. This local text is classified without a Groq call. For Q&A, relevant extracted text is sent to Groq. Therefore classification is local, but Q&A is not fully private.

Run the app by double-clicking backend/start-backend.bat and opening frontend/index.html. Stop it with Ctrl+C. The old Node backend is only a storage/QA fallback; use the Python backend for TF-IDF classification.

This is a local demo with no login, MySQL, multi-user access controls, or healthcare-grade security. Use fictional samples only. OCR and ML predictions can be wrong; uncertain predictions require manual review. The model does not diagnose and cannot advise on medication doses.
SCAN-MODALITY CNN
- The CNN classifies only CT, MRI, ultrasound, or X-ray. It does not identify medical conditions.
- Keep the extracted dataset under data/modality_dataset/; expected class folders are CT, MRI, US, and XRAY.
- Run install-vision-deps.bat, then train-modality-model.bat. The model is saved under models/ and ignored by Git.
- The /api/classify-modality endpoint handles image files and PDFs. The frontend tries it only when extracted text is sparse or the text model says imaging.
- Low-confidence or mixed-modality PDFs return to manual review. All confidently classified scans are saved in the existing imaging category.
