"""Local file and metadata storage helpers."""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.utils import secure_filename

from config import ALLOWED_CATEGORIES, ALLOWED_EXTENSIONS, MAX_FILE_BYTES, STORAGE_DIR


def list_documents():
    index_path = STORAGE_DIR / "metadata.jsonl"
    if not index_path.exists():
        return []
    records = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(records))


def save_document(uploaded, requested_category, extracted_text, modality=""):
    name = secure_filename(uploaded.filename.replace("\\", "/").split("/")[-1])[:100] or "upload"
    file_extension = Path(name).suffix.lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Supported files: PDF, JPG, PNG, and TXT.")
    content = uploaded.read(MAX_FILE_BYTES + 1)
    if not content:
        raise ValueError("Choose a file to upload.")
    if len(content) > MAX_FILE_BYTES:
        raise OverflowError("File exceeds the 20 MB limit.")

    category = requested_category if requested_category in ALLOWED_CATEGORIES else "pending"
    document_id = str(uuid.uuid4())
    category_dir = STORAGE_DIR / category
    text_dir = STORAGE_DIR / "text"
    category_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    saved_path = category_dir / f"{document_id}_{name}"
    saved_path.write_bytes(content)
    extracted_text = (extracted_text or "")[:30000]
    text_path = text_dir / f"{document_id}.txt"
    if extracted_text:
        text_path.write_text(extracted_text, encoding="utf-8")

    record = {
        "id": document_id,
        "originalName": name,
        "category": category,
        "modality": modality if category == "imaging" and modality in {"CT", "MRI", "US", "XRAY"} else None,
        "relativePath": saved_path.relative_to(STORAGE_DIR).as_posix(),
        "textPath": text_path.relative_to(STORAGE_DIR).as_posix() if extracted_text else None,
        "sizeBytes": len(content),
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "textReady": bool(extracted_text),
    }
    with (STORAGE_DIR / "metadata.jsonl").open("a", encoding="utf-8") as index_file:
        index_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    record["storagePath"] = str(saved_path)
    record["suggestedCategory"] = category
    return record


def delete_document(document_id):
    records = list_documents()
    target = next((record for record in records if record.get("id") == document_id), None)
    if target is None:
        return None

    storage_root = STORAGE_DIR.resolve()
    for key in ("relativePath", "textPath"):
        relative_path = target.get(key)
        if not relative_path:
            continue
        file_path = (STORAGE_DIR / relative_path).resolve()
        if file_path.is_relative_to(storage_root) and file_path.is_file():
            file_path.unlink()

    remaining = [record for record in records if record.get("id") != document_id]
    index_path = STORAGE_DIR / "metadata.jsonl"
    temporary_index = STORAGE_DIR / "metadata.jsonl.tmp"
    temporary_index.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in reversed(remaining)),
        encoding="utf-8",
    )
    temporary_index.replace(index_path)
    return {"id": document_id, "originalName": target.get("originalName")}
