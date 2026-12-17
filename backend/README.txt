# Python LOCAL FILE STORAGE AND DOCUMENT Q&A

This learning prototype uses a Python Flask backend. The old Node.js backend remains available as a fallback. Both use the same API routes and local storage format.

## Start Python backend
1. Stop any backend already running with Ctrl+C.
2. Put your valid Groq API key in `backend/.env`; do not share it or commit it.
3. Double-click `backend/start-backend.bat`. On first run it creates `.venv` and installs `requirements.txt`.
4. Open `frontend/index.html` in your browser and upload fictional sample documents.
5. Ask questions under “Ask your records”. It searches all saved docs by default; select a document to narrow the search.

Install Python 3.9 or newer first. Package installation on the first launch needs an internet connection.

## Backend modules
- `main.py`: Flask API routes.
- `classifier.py`: Groq document type classification.
- `groq_client.py`: shared Groq API requests.
- `qa.py`: selects relevant pages and answers questions.
- `storage.py`: saves originals, extracted text, and metadata.
- `config.py`: shared paths, categories, and model configuration.

PDF extraction and image OCR run in the browser (`frontend/script.js`); the server receives extracted text. Images up to 8 MB are also passed to Groq during classification.

## Node fallback
Stop the Python server, then double-click `backend/start-node-backend.bat`.

## Limitations and privacy
- This is a local demo with no login, MySQL, multi-user access controls, or healthcare-grade security. Use fictional samples only.
- Groq calls require a valid API key and available quota. Relevant document text is sent to Groq when classifying or answering; the original file is sent only for image classification when under 8 MB.
- Browser OCR may be inaccurate. Up to 10 scanned PDF pages are OCRed and extracted text is capped at 30,000 characters.
- Q&A can quote prescription directions but cannot determine or change a medication dose.
- Upload limit: 20 MB. Accepted: PDF, JPG, PNG, TXT.

Stop the backend by pressing Ctrl+C in its window.

Saved files can be deleted from the dashboard. Deleting removes the stored original, extracted text, and metadata entry.

