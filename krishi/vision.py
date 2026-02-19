"""
Simple crop/plant image analysis helpers.

This module is designed to work out-of-the-box with no heavy ML deps.
Optionally, it can call Hugging Face Inference API if HF_API_TOKEN is set.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import requests


def _hf_headers() -> Dict[str, str]:
    token = os.environ.get("HF_API_TOKEN", "").strip()
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def analyze_image_with_hf(
    image_bytes: bytes,
    model: str = "google/vit-base-patch16-224",
    timeout_s: int = 30,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    """
    Returns (predictions, error).
    predictions is a list like: [{"label": "...", "score": 0.87}, ...]
    """
    headers = _hf_headers()
    if not headers:
        return None, "Set env var HF_API_TOKEN to enable AI image detection."

    url = f"https://api-inference.huggingface.co/models/{model}"
    try:
        r = requests.post(url, headers=headers, data=image_bytes, timeout=timeout_s)
        if r.status_code != 200:
            return None, f"Hugging Face API error {r.status_code}: {r.text[:250]}"
        data = r.json()
    except Exception as e:
        return None, f"Failed to call Hugging Face API: {e}"

    if isinstance(data, dict) and data.get("error"):
        return None, str(data["error"])[:250]

    if not isinstance(data, list):
        return None, "Unexpected response from Hugging Face API."

    preds: List[Dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict) and "label" in item and "score" in item:
            preds.append({"label": str(item["label"]), "score": float(item["score"])})
    preds.sort(key=lambda x: x["score"], reverse=True)
    return preds, None

