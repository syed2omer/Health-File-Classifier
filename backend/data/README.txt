Put your partner's 170 MB CSV file in this folder and name it:

medical_documents.csv

Required columns: text and category. If present, original_label is used to split broad categories into specific dashboard sections. CSV files in this folder are excluded from Git so the dataset is not uploaded.

Then double-click backend/train-model.bat. If the trainer reports category labels that are not mapped, inspect them and add a deliberate mapping in backend/train_model.py before training again.

You can also put manually curated, text-based PDF examples in backend/data/raw, inside these folders: discharge_summaries, lab_reports, prescriptions, immunizations, vision_reports, allergies, insurance_documents, and x_rays_scans_others. The trainer extracts their text and adds them to training only (not evaluation). Scanned PDFs without a text layer are skipped; OCR is not run during training. Images in raw are not used by the TF-IDF trainer.

Manual corrections made in the app are saved locally to feedback.jsonl and included in training only. This file can contain sensitive document text and is excluded from Git. To clear correction history, stop the backend and delete backend/data/feedback.jsonl.
