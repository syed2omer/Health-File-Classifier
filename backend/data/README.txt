Put your partner's 170 MB CSV file in this folder and name it:

medical_documents.csv

Required column names: text and category. CSV files in this folder are excluded from Git so the dataset is not uploaded.

Then double-click backend/train-model.bat. If the trainer reports category labels that are not mapped, inspect them and add a deliberate mapping in backend/train_model.py before training again.
