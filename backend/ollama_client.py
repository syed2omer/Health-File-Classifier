"""Local Ollama chat wrapper. Requests stay on this computer."""
import requests

from config import OLLAMA_MODEL, OLLAMA_URL


def chat(messages, *, json_mode=False, max_tokens=700):
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "30m",
        "think": False,
        "options": {"temperature": 0, "num_predict": min(max_tokens, 350), "num_ctx": 4096},
    }
    if json_mode:
        payload["format"] = "json"
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=(5, 300))
    except requests.RequestException as error:
        raise RuntimeError(
            "Could not reach local Ollama. Start Ollama and make sure the configured Qwen model is installed."
        ) from error
    if response.status_code == 404:
        raise RuntimeError(
            f"Ollama could not find model '{OLLAMA_MODEL}'. Pull that model, then restart the backend."
        )
    if not response.ok:
        raise RuntimeError(f"Local Ollama request failed ({response.status_code}). Check Ollama and the model.")
    try:
        content = response.json().get("message", {}).get("content", "").strip()
    except (ValueError, AttributeError) as error:
        raise RuntimeError("Ollama returned an unreadable response.") from error
    if not content:
        raise RuntimeError("Ollama returned an empty response.")
    return content


def model_available():
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        response.raise_for_status()
        models = response.json().get("models", [])
        return any(item.get("name") == OLLAMA_MODEL or item.get("name", "").startswith(OLLAMA_MODEL + ":") for item in models)
    except (requests.RequestException, ValueError, AttributeError):
        return False
