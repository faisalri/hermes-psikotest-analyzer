import base64
from pathlib import Path
from typing import List, Optional
import requests
from config.settings import OLLAMA_BASE_URL


def check_ollama_health(base_url: str = OLLAMA_BASE_URL) -> tuple[bool, List[str]]:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


def encode_image_base64(image_path: str | Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def generate_chat(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    image_paths: Optional[List[str | Path]] = None,
    keep_alive: str = "2m",
    temperature: float = 0.2,
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = 180,
) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_msg = {"role": "user", "content": prompt}
    if image_paths:
        user_msg["images"] = [encode_image_base64(p) for p in image_paths]
    messages.append(user_msg)

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": temperature},
    }

    resp = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("message", {}).get("content", "").strip()