"""Train the local scan-modality CNN from the Hugging Face image folders.

This model predicts only the imaging modality (CT, MRI, ultrasound, or X-ray).
It does not detect fractures, disease, or other medical findings.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    import tensorflow as tf
except ImportError:
    print("TensorFlow is not installed. Run backend\\install-vision-deps.bat first.")
    raise SystemExit(1)


BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
MODEL_DIR = BACKEND_DIR / "models"
MODEL_PATH = MODEL_DIR / "modality_classifier.keras"
METADATA_PATH = MODEL_DIR / "modality_classifier_metadata.json"
CLASS_NAMES = ["CT", "MRI", "US", "XRAY"]
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42


def find_dataset_root():
    candidates = [
        DATA_DIR / "modality_dataset",
        DATA_DIR / "modality_dataset" / "modality_dataset",
        DATA_DIR / "raw" / "modality_dataset",
    ]
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / name).is_dir() for name in CLASS_NAMES):
            return candidate
    checked = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        "Could not find the four class folders CT, MRI, US, and XRAY.\n"
        "Expected a folder such as backend/data/modality_dataset/CT.\n"
        f"Checked:\n{checked}"
    )


def count_images(folder):
    allowed = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    return sum(1 for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in allowed)


def build_model(number_of_classes):
    keras = tf.keras
    augmentation = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.04),
            keras.layers.RandomZoom(0.08),
        ],
        name="training_augmentation",
    )

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    values = augmentation(inputs)
    values = keras.layers.Rescaling(1.0 / 255.0, name="rescale")(values)

    for filters in (32, 64, 128):
        values = keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(values)
        values = keras.layers.MaxPooling2D()(values)
        values = keras.layers.BatchNormalization()(values)

    values = keras.layers.GlobalAveragePooling2D()(values)
    values = keras.layers.Dense(128, activation="relu")(values)
    values = keras.layers.Dropout(0.35)(values)
    outputs = keras.layers.Dense(number_of_classes, activation="softmax", name="modality")(values)

    model = keras.Model(inputs, outputs, name="health_scan_modality_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    dataset_root = find_dataset_root()
    print(f"Reading image folders from: {dataset_root}")
    for class_name in CLASS_NAMES:
        count = count_images(dataset_root / class_name)
        print(f"  {class_name}: {count:,} images")
        if count < 2:
            raise ValueError(f"The {class_name} folder needs at least two supported images.")

    common_options = {
        "directory": str(dataset_root),
        "labels": "inferred",
        "label_mode": "int",
        "class_names": CLASS_NAMES,
        "validation_split": 0.2,
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
    }
    training_data = tf.keras.utils.image_dataset_from_directory(
        subset="training",
        shuffle=True,
        **common_options,
    )
    validation_data = tf.keras.utils.image_dataset_from_directory(
        subset="validation",
        shuffle=False,
        **common_options,
    )

    training_data = training_data.prefetch(tf.data.AUTOTUNE)
    validation_data = validation_data.prefetch(tf.data.AUTOTUNE)
    model = build_model(len(CLASS_NAMES))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            mode="max",
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001,
        ),
    ]
    print("Training a modality-only CNN. This can take several minutes on CPU.")
    history = model.fit(
        training_data,
        validation_data=validation_data,
        epochs=20,
        callbacks=callbacks,
    )
    results = model.evaluate(validation_data, verbose=0, return_dict=True)
    model.save(MODEL_PATH)

    metadata = {
        "classes": CLASS_NAMES,
        "inputSize": list(IMAGE_SIZE),
        "validationAccuracy": float(results.get("accuracy", 0.0)),
        "validationLoss": float(results.get("loss", 0.0)),
        "epochsCompleted": len(history.history.get("loss", [])),
        "datasetFolder": str(dataset_root.relative_to(BACKEND_DIR)),
        "trainedAtUtc": datetime.now(timezone.utc).isoformat(),
        "task": "modality classification only; no diagnosis",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved CNN: {MODEL_PATH}")
    print(f"Validation accuracy on this random image split: {results.get('accuracy', 0.0):.1%}")
    print("This validation score is a first check, not a guarantee for images from other sources.")


if __name__ == "__main__":
    main()