# Health File Classifier

A local demo that sorts healthcare documents into eight dashboard sections, stores files on this computer, and answers questions using extracted document text and Groq.

## Project layout

- `frontend/` — the browser page, styles, and browser-side PDF/OCR extraction.
- `backend/` — the Python Flask API and its focused backend modules.
- `backend/storage/` — local uploads, extracted text, and metadata (ignored by Git).
- `samples/` — fictional example text files for trying the demo.

## Run it on Windows

1. Install Python 3.9 or newer.
2. Put your Groq key in `backend/.env`. Start from `backend/.env.example` if needed. Never commit `.env`.
3. Double-click `backend/start-backend.bat`. On first launch, it creates a local virtual environment and installs requirements.
4. Open `frontend/index.html` in a browser.
5. Keep the backend window open while uploading or asking questions.

The old Node backend remains as a fallback. Start it with `backend/start-node-backend.bat` after stopping the Python server.

## Notes

- The webpage extracts text from PDFs and OCRs images in the browser. The backend stores the original and extracted text, calls Groq for classification and Q&A, and returns JSON responses.
- Uploaded originals and extracted contents stay in `backend/storage`; this directory is excluded from Git.
- This is a local learning prototype, not a production healthcare system. It has no login or production-grade privacy and security controls. Use fictional sample files only.

Saved files can be deleted from the dashboard; deletion removes the original file, extracted text, and metadata entry from local storage.

