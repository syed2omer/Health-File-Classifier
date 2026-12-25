"""Train and evaluate the local TF-IDF healthcare document classifier."""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


BACKEND_DIR = Path(__file__).resolve().parent
CSV_PATH = BACKEND_DIR / "data" / "medical_documents.csv"
MODEL_PATH = BACKEND_DIR / "models" / "document_classifier.joblib"
MAX_ROWS_PER_CLASS = 2500
MAX_TEXT_CHARACTERS = 12000
RANDOM_SEED = 42

# Dataset labels are normalized to the category IDs used by the dashboard.
LABEL_ALIASES = {
    "prescription": "prescription", "prescriptions": "prescription", "rx": "prescription",
    "medication": "prescription", "medications": "prescription", "medical prescription": "prescription",
    "lab": "lab", "labs": "lab", "lab report": "lab", "lab reports": "lab",
    "laboratory": "lab", "laboratory report": "lab", "test result": "lab", "test results": "lab",
    "imaging": "imaging", "scan": "imaging", "scans": "imaging", "xray": "imaging",
    "x ray": "imaging", "x rays": "imaging", "radiology": "imaging", "radiograph": "imaging",
    "immunization": "immunization", "immunizations": "immunization", "vaccination": "immunization",
    "vaccinations": "immunization", "vaccine record": "immunization",
    "vision": "vision", "vision report": "vision", "eye exam": "vision", "eye report": "vision",
    "allergy": "allergies", "allergies": "allergies", "allergy report": "allergies",
    "discharge": "discharge", "discharge summary": "discharge", "discharge summaries": "discharge",
    "insurance": "insurance", "insurance document": "insurance", "insurance documents": "insurance",
    "insurance claim": "insurance", "doctor notes": "unknown", "hospital records": "unknown",
    "other": "unknown", "unknown": "unknown", "miscellaneous": "unknown",
}


def normalize_label(raw_label):
    return LABEL_ALIASES.get(" ".join(str(raw_label or "").strip().lower().replace("_", " ").replace("-", " ").split()))


def read_balanced_dataset(path):
    samples = defaultdict(list)
    seen = Counter()
    unmapped = Counter()
    empty_text = 0
    rng = random.Random(RANDOM_SEED)
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not {"text", "category"}.issubset(set(reader.fieldnames)):
            raise ValueError("CSV must contain columns named 'text' and 'category'.")
        for row in reader:
            label = normalize_label(row.get("category"))
            text = " ".join(str(row.get("text") or "").split())[:MAX_TEXT_CHARACTERS]
            if not text:
                empty_text += 1
                continue
            if label is None:
                unmapped[str(row.get("category") or "<empty>")] += 1
                continue
            seen[label] += 1
            bucket = samples[label]
            if len(bucket) < MAX_ROWS_PER_CLASS:
                bucket.append(text)
            else:
                replacement_index = rng.randrange(seen[label])
                if replacement_index < MAX_ROWS_PER_CLASS:
                    bucket[replacement_index] = text

    if unmapped:
        labels = ", ".join(f"{name} ({count})" for name, count in unmapped.most_common())
        raise ValueError(
            "The CSV has labels that are not mapped to dashboard sections: " + labels +
            ". Add a deliberate mapping in LABEL_ALIASES before training; do not guess a section."
        )
    usable = {label: texts for label, texts in samples.items() if len(texts) >= 2}
    if len(usable) < 2:
        raise ValueError("At least two mapped categories with two or more non-empty examples each are required.")
    if empty_text:
        print(f"Skipped {empty_text} rows with empty text.")
    print("Training examples by category:")
    for label, texts in sorted(usable.items()):
        print(f"  {label}: {len(texts)} (sampled from {seen[label]})")
    if "unknown" not in usable:
        print("Note: the CSV has no 'other/unknown' examples; unseen document types may be misclassified.")
    texts = [text for label, values in usable.items() for text in values]
    labels = [label for label, values in usable.items() for _ in values]
    return texts, labels


def main():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {CSV_PATH}\nPut your file at backend/data/medical_documents.csv."
        )
    texts, labels = read_balanced_dataset(CSV_PATH)
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=RANDOM_SEED, stratify=labels,
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, strip_accents="unicode", stop_words="english",
            ngram_range=(1, 2), max_features=80000, min_df=2, sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED,
        )),
    ])
    print(f"Training on {len(x_train)} rows; holding out {len(x_test)} for evaluation...")
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, zero_division=0))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Model saved to: {MODEL_PATH}")
    print("Check per-category precision and recall before relying on automatic sorting.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Training stopped: {error}")
