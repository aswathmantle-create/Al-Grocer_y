import base64
import json
import mimetypes
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

from schema import HEADERS


class DeepSeekError(Exception):
    """Custom exception for DeepSeek API errors."""
    pass


def _encode_image(image_bytes: bytes, filename: Optional[str]) -> Tuple[str, str]:
    mime_type, _ = mimetypes.guess_type(filename or "")
    if not mime_type:
        mime_type = "image/jpeg"
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return mime_type, b64


def _build_prompt(
    sku: str,
    base_code: str,
    brand: str,
    lulu_ean: str,
    lulu_product_type: str,
) -> str:
    return (
        "You are a catalog attribute extraction engine for freshfood/department store products. "
        "Use the product images as the source of truth. Perform OCR and understanding in one step.\n\n"
        "Return ONLY a valid JSON object with exactly these keys:\n"
        + ", ".join(HEADERS)
        + "\n\n"
        "Rules:\n"
        "- Output machine-ready JSON only. No markdown.\n"
        "- If unknown, use an empty string.\n"
        "- Pass-through fields must match the provided inputs.\n"
        "- name = Brand + Product Type + Variant + Pack Size. Example: Britannia Chocolate Biscuits 200 g.\n"
        "- attributes__product_title = same as name but limited to 75 characters.\n"
        "- attributes__keywords = lowercase search words, comma separated. Example: chocolate biscuit, sweet snack.\n"
        "- Bullet points must start with the value itself, no marketing language.\n"
        "- attributes__product_description must be 150-200 words about product type, taste, usage, storage. "
        "No claims like best or premium.\n"
        "- attributes__pack_type examples: Pouch, Box, Bottle, Can.\n"
        "- attributes__product_form examples: Solid, Liquid, Powder, Paste.\n"
        "- attributes__storage_type examples: Ambient, Refrigerated, Frozen.\n"
        "- Compliance fields must be Yes/No when known.\n\n"
        "Pass-through inputs:\n"
        f"sku: {sku}\n"
        f"base_code: {base_code}\n"
        f"attributes__brand: {brand}\n"
        f"attributes__lulu_ean: {lulu_ean}\n"
        f"attributes__lulu_product_type: {lulu_product_type}\n"
    )


def _coerce_result(data: Dict[str, str]) -> Dict[str, str]:
    result = {key: "" for key in HEADERS}
    for key in HEADERS:
        if key in data and data[key] is not None:
            result[key] = str(data[key]).strip()
    return result


def _extract_json(raw_text: str) -> Dict[str, str]:
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def extract_attributes(
    *,
    base_url: str,
    api_key: str,
    model: str,
    sku: str,
    base_code: str,
    brand: str,
    lulu_ean: str,
    lulu_product_type: str,
    images: List[Tuple[bytes, str]],
    timeout_s: int = 120,
) -> Dict[str, str]:
    prompt = _build_prompt(sku, base_code, brand, lulu_ean, lulu_product_type)

    content: List[Dict[str, Dict[str, str]]] = [{"type": "text", "text": prompt}]
    for image_bytes, filename in images:
        mime_type, b64 = _encode_image(image_bytes, filename)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{b64}"},
            }
        )

    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You extract catalog attributes."},
            {"role": "user", "content": content},
        ],
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    response = requests.post(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout_s,
    )
    if response.status_code != 200:
        raise DeepSeekError(f"API Error {response.status_code}: {response.text}")
    
    response.raise_for_status()

    data = response.json()
    raw_text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    parsed = _extract_json(raw_text)
    return _coerce_result(parsed)
