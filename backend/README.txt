PYTHON LOCAL FILE STORAGE AND DOCUMENT Q&A

This learning prototype now uses a Python Flask backend. The existing Node.js backend remains available as a fallback. Both backends use the same API routes, local storage folders, metadata format, and Groq model so the webpage can continue to use its existing API calls.

START THE PYTHON BACKEND
1. If another backend is running, click its window and press Ctrl+C. Only one backend can use port 8081 at a time.
2. Open backend/.env and put your valid Groq key after GROQ_API_KEY=. Do not share the key or put it in the webpage.
3. Double-click backend/start-backend.bat. On first run, it creates a Python virtual environment and installs the packages listed in requirements.txt. Keep this window open.
4. Open outputs/health-file-sorter.html in a browser and upload fictional sample files.
5. Use “Ask your records” to search all saved documents, or select a document. Summaries appear only when explicitly requested.

PYTHON REQUIREMENT
Install Python 3.9 or newer and select “Add Python to PATH” during installation. The startup script creates backend/.venv automatically. It needs an internet connection to install Python packages the first time.

NODE.JS FALLBACK
To run the older Node backend instead, double-click backend/start-node-backend.bat. Stop the other server first so the port is free.

WHAT IS STORED / SENT
- Original uploads are saved in backend/storage/<section>.
- Browser-extracted PDF text and OCR text are saved in backend/storage/text.
- During classification, extracted text is sent to Groq. Image uploads up to 8 MB are also sent for document-type recognition; the model is instructed not to diagnose images.
- During Q&A, up to six relevant page excerpts and the question are sent to Groq. The original file is not sent for Q&A.
- Metadata is in backend/storage/metadata.jsonl. The key is loaded from backend/.env and is not part of the webpage.

LIMITS AND SAFETY
- Demo only: no login, MySQL, multi-user access controls, or healthcare-grade audit/security safeguards. Use synthetic samples only, never real patient records.
- Groq needs a valid API key and available quota. If unavailable, local keyword matching may still classify recognizable text; ambiguous files need manual review.
- Scanned PDFs use browser OCR, which can make errors. At most 10 scanned pages are OCRed per PDF, and extraction is capped at 30,000 characters.
- Q&A depends on extracted text. Check the original for important values. The assistant can quote prescription directions but should not decide or change a dose.
- Accepted formats: PDF, JPG, PNG, TXT. Maximum upload size: 20 MB. Images over 8 MB are not sent for visual AI classification.

STOP THE BACKEND
Click its window and press Ctrl+C.
