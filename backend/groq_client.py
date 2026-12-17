"""Small shared wrapper for Groq chat-completions requests."""
import os

import requests

from config import GROQ_MODEL, GROQ_URL


def chat(messages, *, json_mode=False, max_tokens=700):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Add a valid Groq API key in backend/.env and restart the backend.")
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "none",
        "store": False,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        response = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=45,
        )
    except requests.RequestException as error:
        raise RuntimeError("Could not reach Groq. Check your internet connection and try again.") from error
    if not response.ok:
        raise RuntimeError(f"Groq request failed ({response.status_code}). Check the key and account limits.")
    try:
        return response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError("Groq returned an empty or unreadable response.") from error
