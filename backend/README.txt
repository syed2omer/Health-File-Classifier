LOCAL FILE STORAGE AND DOCUMENT Q&A

This learning prototype stores originals and extracted text on this computer. During upload, Groq classifies the document into one of eight sections: prescription, lab, imaging, immunization, vision, allergies, discharge, or insurance. If classification is unclear or the AI is unavailable, local text matching is tried; if it still cannot classify confidently, the page asks you to choose a section.

START OR RESTART
1. If the backend window is open, click it and press Ctrl+C.
2. Check that your Groq API key in backend/.env is valid. Never share the key in chat or place it in the webpage.
3. Double-click backend/start-backend.bat and leave its window open.
4. Open outputs/health-file-sorter.html in your browser.
5. Upload sample documents. You should see a “Reading and classifying…” notice, then the file should save to the suggested section.
6. Use “Ask your records” to search all saved documents, or select one document. Summaries appear only when explicitly requested.

WHAT IS STORED / SENT
- Original uploads are saved in backend/storage/<section>.
- Browser-extracted PDF text and image OCR text is saved in backend/storage/text.
- For classification, extracted text is sent to Groq; image files are also sent for visual document-type recognition when they are 8 MB or smaller. The model must classify image type only and is instructed not to diagnose.
- When you ask a question, up to six relevant page excerpts and your question are sent to Groq. The original file is not sent for Q&A.
- Metadata is in backend/storage/metadata.jsonl. The API key stays in backend/.env.

LIMITS AND SAFETY
- This is a local demo without login, MySQL, multi-user access controls, or healthcare-grade audit/security safeguards. Use synthetic samples only, never real patient records.
- Groq requires a working key and available account quota. If Groq is unavailable, local keyword matching may still sort recognizable text; ambiguous files require your choice.
- Scanned PDFs are OCRed in the browser. OCR can misread text, and at most 10 scanned pages are OCRed per PDF. PDF text extraction is capped at 30,000 characters.
- Q&A answers depend on extracted text. Check the original document for important values. The assistant can quote medication directions but should not determine or change a dose.
- Accepted formats: PDF, JPG, PNG, TXT. Maximum upload size: 20 MB. Images over 8 MB are not sent for visual AI classification.

STOP
Click the backend window and press Ctrl+C.
